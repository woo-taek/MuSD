# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Multi-resolution readout (MRD) critic on the frozen SD3 teacher.

The teacher is frozen. Only small readout heads are trained, on the image-stream hidden states
of selected MMDiT joint blocks (1-based; MuSD uses blocks 10 and 12 of 24). The teacher runs only
up to the last selected block.

Each selected block feeds one ``MRDReadout``: the token grid is LayerNorm-ed, then copied to
``scales`` resolutions by a fixed binomial blur + subsample (stride ``stage_stride`` per scale).
With ``band_pass = a`` each scale reads ``d[s] - a * up(d[s+1])`` (its own octave at full strength,
everything coarser at ``1 - a``); the coarsest scale keeps the low-pass residual. Every scale has its
own conv trunk and a 1x1 logit head, so each one is a separate hinge branch, and the gradient that
a coarse branch sends back to the generator is band-limited by the adjoint of the blur. A final
head reads all logit maps (``concat``) or their means (``pool``).

With ``num_steps > 0`` (few-step student) the heads also get a learned per-step shift (zero init)
that tells them which generator step produced the sample.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.nn.utils import spectral_norm

from .networks import FlowMatchSchedule, broadcast_sigma, sd3_hidden_size, sd3_num_layers


def sn_linear(in_f: int, out_f: int, bias: bool = True) -> nn.Linear:
    return spectral_norm(nn.Linear(in_f, out_f, bias=bias))


def sn_conv2d(in_c: int, out_c: int, k: int, s: int = 1, p: int = 0, bias: bool = True) -> nn.Conv2d:
    return spectral_norm(nn.Conv2d(in_c, out_c, k, s, p, bias=bias))


def tokens_to_grid(x: torch.Tensor, grid_hw) -> torch.Tensor:
    """``[B, N, C] -> [B, C, H, W]``."""

    h, w = grid_hw
    b, n, c = x.shape
    if h * w != n:
        raise ValueError(f"Grid {h}x{w} does not match {n} image tokens.")
    return x.transpose(1, 2).reshape(b, c, h, w)


def _binomial_kernel(channels: int) -> torch.Tensor:
    k1 = torch.tensor([1.0, 2.0, 1.0])
    return ((k1[:, None] * k1[None, :]) / 16.0)[None, None].repeat(channels, 1, 1, 1)


class BlurPool(nn.Module):
    """Fixed [1,2,1]^2/16 blur then 2x average-pool, repeated log2(factor) times (anti-aliased downsample)."""

    def __init__(self, channels: int, factor: int = 2):
        super().__init__()
        if factor < 2 or (factor & (factor - 1)):
            raise ValueError(f"factor must be a power of two >= 2, got {factor}.")
        self.factor = int(factor)
        self.groups = channels
        self.register_buffer("kernel", _binomial_kernel(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.factor.bit_length() - 1):
            x = nn.functional.conv2d(nn.functional.pad(x, (1, 1, 1, 1), mode="reflect"),
                                     self.kernel.to(x.dtype), groups=self.groups)
            x = nn.functional.avg_pool2d(x, 2)
        return x


class BlurUp(nn.Module):
    """Nearest 2x upsample then the same fixed blur, repeated log2(factor) times (partner of BlurPool)."""

    def __init__(self, channels: int, factor: int = 2):
        super().__init__()
        if factor < 2 or (factor & (factor - 1)):
            raise ValueError(f"factor must be a power of two >= 2, got {factor}.")
        self.factor = int(factor)
        self.groups = channels
        self.register_buffer("kernel", _binomial_kernel(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.factor.bit_length() - 1):
            x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            x = nn.functional.conv2d(nn.functional.pad(x, (1, 1, 1, 1), mode="reflect"),
                                     self.kernel.to(x.dtype), groups=self.groups)
        return x


class MRDReadout(nn.Module):
    """Parallel readouts of one token grid at ``scales`` resolutions (see the module docstring)."""

    def __init__(self, in_ch: int, mid_ch: int = 256, scales: int = 4, groups: int = 32,
                 stage_stride: int = 2, band_pass: float = 0.5, num_steps: int = 0):
        super().__init__()
        if stage_stride < 2 or (stage_stride & (stage_stride - 1)):
            raise ValueError(f"stage_stride must be a power of two >= 2, got {stage_stride}.")
        if not 0.0 <= float(band_pass) <= 1.0:
            raise ValueError(f"band_pass must be in [0, 1], got {band_pass}.")
        self.norm = nn.LayerNorm(in_ch)
        self.downs = nn.ModuleList([nn.Identity()] + [BlurPool(in_ch, stage_stride ** s) for s in range(1, scales)])
        self.band_pass = float(band_pass)
        self.ups = (nn.ModuleList([BlurUp(in_ch, stage_stride) for _ in range(scales - 1)])
                    if self.band_pass > 0 else None)
        self.trunks = nn.ModuleList([nn.Sequential(
            sn_conv2d(in_ch, mid_ch, 3, 1, 1), nn.GroupNorm(groups, mid_ch), nn.SiLU(),
            sn_conv2d(mid_ch, mid_ch, 3, 1, 1), nn.GroupNorm(groups, mid_ch), nn.SiLU(),
        ) for _ in range(scales)])
        self.heads = nn.ModuleList([sn_conv2d(mid_ch, 1, 1) for _ in range(scales)])
        self.scales = scales
        self.stage_stride = stage_stride
        self.num_steps = int(num_steps)
        self.step_emb = (nn.ModuleList([nn.Embedding(self.num_steps, mid_ch) for _ in range(scales)])
                         if self.num_steps > 0 else None)
        if self.step_emb is not None:
            for e in self.step_emb:
                nn.init.zeros_(e.weight)

    def branch_inputs(self, h: torch.Tensor) -> List[torch.Tensor]:
        maps = [down(h) for down in self.downs]
        if self.band_pass <= 0:
            return maps
        a = self.band_pass
        return [maps[s] - a * self.ups[s](maps[s + 1]) if s + 1 < len(maps) else maps[s] for s in range(len(maps))]

    def forward(self, x: torch.Tensor, grid_hw, step: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """``step``: LongTensor [B] of 0-based generator steps, or None."""

        h = tokens_to_grid(self.norm(x.float()), grid_hw)
        outs = []
        for s, (hs, trunk, head) in enumerate(zip(self.branch_inputs(h), self.trunks, self.heads)):
            a = trunk[:2](hs)                                   # conv, GroupNorm
            if self.step_emb is not None and step is not None:
                a = a + self.step_emb[s](step)[:, :, None, None]
            outs.append(head(trunk[3:](trunk[2](a))))
        return outs


class MRDHeads(nn.Module):
    """All trainable critic parameters: one ``MRDReadout`` per feature layer plus the final head.

    Outputs ``{"layer{N}_s{s}": [B, 1, H_s, W_s], ..., "final": [B, 1]}``.
    """

    def __init__(self, hidden_size: int = 1536, feature_layers: Sequence[int] = (10, 12),
                 readout_dim: int = 256, final_dim: int = 256, groups: int = 32, grid_hw=(64, 64),
                 final_agg: str = "concat", scales: int = 4, stage_stride: int = 2,
                 band_pass: float = 0.5, num_steps: int = 0):
        super().__init__()
        self.band_pass = float(band_pass)
        self.num_steps = int(num_steps)
        self.feature_layers = tuple(int(v) for v in feature_layers)
        self.layer_keys = tuple(f"layer{layer}" for layer in self.feature_layers)
        self.scales = int(scales)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.final_agg = str(final_agg)
        if self.final_agg not in ("concat", "pool"):
            raise ValueError(f"Unsupported final_agg '{self.final_agg}'. Use 'concat' or 'pool'.")
        self.readouts = nn.ModuleDict({key: MRDReadout(
            hidden_size, readout_dim, scales=scales, groups=groups, stage_stride=stage_stride,
            band_pass=self.band_pass, num_steps=self.num_steps) for key in self.layer_keys})

        h, w = self.grid_hw
        sh = stage_stride.bit_length() - 1
        if (h >> ((scales - 1) * sh)) < 1 or (w >> ((scales - 1) * sh)) < 1:
            raise ValueError(f"A {h}x{w} token grid is too small for {scales} scales at stride {stage_stride}.")
        per_layer = sum((h >> (s * sh)) * (w >> (s * sh)) for s in range(scales))
        self.n_branches = len(self.layer_keys) * scales
        final_in_dim = len(self.layer_keys) * per_layer if self.final_agg == "concat" else self.n_branches
        self.final_in_dim = final_in_dim
        self.final_head = nn.Sequential(sn_linear(final_in_dim, final_dim), nn.SiLU(), sn_linear(final_dim, 1))
        self.final_step_emb = nn.Embedding(self.num_steps, final_dim) if self.num_steps > 0 else None
        if self.final_step_emb is not None:
            nn.init.zeros_(self.final_step_emb.weight)

    def branch_keys(self) -> tuple:
        return tuple(f"{key}_s{s}" for key in self.layer_keys for s in range(self.scales)) + ("final",)

    def forward(self, features: Dict[str, torch.Tensor], grid_hw=None,
                step: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if step is not None and self.num_steps == 0:
            raise ValueError("step was given but the critic was built with num_steps=0.")
        grid_hw = self.grid_hw if grid_hw is None else (int(grid_hw[0]), int(grid_hw[1]))
        if self.final_agg == "concat" and grid_hw != self.grid_hw:
            raise ValueError(f"final_agg='concat' fixes the final head to a {self.grid_hw} grid, got {grid_hw}.")
        outputs: Dict[str, torch.Tensor] = {}
        agg = []
        for key in self.layer_keys:
            for s, logits in enumerate(self.readouts[key](features[key].float(), grid_hw, step=step)):
                outputs[f"{key}_s{s}"] = logits
                flat = logits.flatten(1)
                agg.append(flat if self.final_agg == "concat" else flat.mean(dim=1, keepdim=True))
        z = self.final_head[0](torch.cat(agg, dim=1))
        if self.final_step_emb is not None and step is not None:
            z = z + self.final_step_emb(step)
        outputs["final"] = self.final_head[2](self.final_head[1](z))
        return outputs


class SD3PartialForward(nn.Module):
    """SD3 embedders + ``transformer_blocks[:max(feature_layers)]``; returns the image-stream states."""

    def __init__(self, transformer: nn.Module, feature_layers: Sequence[int] = (10, 12),
                 gradient_checkpointing: bool = False):
        super().__init__()
        self.transformer = transformer
        self.feature_layers = tuple(int(v) for v in feature_layers)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        num_layers = sd3_num_layers(transformer)
        for layer in self.feature_layers:
            if not 1 <= layer <= num_layers:
                raise ValueError(f"Feature layer {layer} is outside 1..{num_layers}.")
        self.max_layer = max(self.feature_layers)

    def _run_block(self, block, hidden_states, encoder_hidden_states, temb):
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(block, hidden_states, encoder_hidden_states, temb,
                                                     use_reentrant=False)
        return block(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=temb)

    def forward(self, hidden_states, timestep, prompt_embeds, pooled_projections) -> Dict[str, torch.Tensor]:
        model = self.transformer
        dtype = next(model.parameters()).dtype
        hidden_states = model.pos_embed(hidden_states.to(dtype))
        temb = model.time_text_embed(timestep.to(dtype), pooled_projections.to(dtype))
        encoder_hidden_states = model.context_embedder(prompt_embeds.to(dtype))
        features: Dict[str, torch.Tensor] = {}
        for idx, block in enumerate(model.transformer_blocks):
            layer = idx + 1
            encoder_hidden_states, hidden_states = self._run_block(block, hidden_states, encoder_hidden_states, temb)
            if layer in self.feature_layers:
                features[f"layer{layer}"] = hidden_states
            if layer >= self.max_layer:
                break
        return features


class MRDCritic(nn.Module):
    """Frozen SD3 teacher (features) + trainable ``MRDHeads`` (``self.Dh``)."""

    def __init__(self, teacher_transformer: nn.Module, feature_layers: Sequence[int] = (10, 12),
                 readout_dim: int = 256, final_dim: int = 256, schedule: Optional[FlowMatchSchedule] = None,
                 gradient_checkpointing: bool = False, groups: int = 32, latent_size: int = 128,
                 final_agg: str = "concat", scales: int = 4, stage_stride: int = 2,
                 band_pass: float = 0.5, num_steps: int = 0):
        super().__init__()
        self.teacher = teacher_transformer.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.schedule = schedule or FlowMatchSchedule()
        hidden_size = sd3_hidden_size(self.teacher)
        self.patch_size = int(self.teacher.config.patch_size)
        grid = int(latent_size) // self.patch_size
        self.partial_forward = SD3PartialForward(self.teacher, feature_layers, gradient_checkpointing)
        self.Dh = MRDHeads(hidden_size=hidden_size, feature_layers=feature_layers, readout_dim=readout_dim,
                           final_dim=final_dim, groups=groups, grid_hw=(grid, grid), final_agg=final_agg,
                           scales=scales, stage_stride=stage_stride, band_pass=band_pass, num_steps=num_steps)

    def grid_hw(self, x_t: torch.Tensor):
        h, w = x_t.shape[-2:]
        return h // self.patch_size, w // self.patch_size

    def extract_features(self, x_t, sigma, prompt_embeds, pooled_projections, *, allow_input_grad: bool = False):
        sigma = broadcast_sigma(sigma, x_t.shape[0], x_t.device)
        timestep = self.schedule.sigma_to_timestep(sigma)
        with torch.enable_grad() if allow_input_grad else torch.no_grad():
            return self.partial_forward(x_t, timestep, prompt_embeds, pooled_projections)


class CriticCall:
    """``critic(x_t, sigma, pe, po, step=...) -> {branch: logits}``.

    Feature extraction always runs on the frozen teacher; ``head`` is ``critic.Dh`` or its DDP wrapper.
    The heads run in fp32 (they are small and spectral norm is sensitive to bf16).
    """

    def __init__(self, critic: MRDCritic, head: nn.Module):
        self.critic = critic
        self.head = head

    def __call__(self, x_t, sigma, prompt_embeds, pooled_projections, allow_input_grad=False, step=None):
        features = self.critic.extract_features(x_t, sigma, prompt_embeds, pooled_projections,
                                                allow_input_grad=allow_input_grad)
        kw = {} if step is None else {"step": step}
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            return self.head(features, self.critic.grid_hw(x_t), **kw)
