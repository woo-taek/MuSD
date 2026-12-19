# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""Teacher and student wrappers for Stable Diffusion 3.5 Medium (rectified flow).

    x_t = (1 - sigma) * x_0 + sigma * eps,     sigma in (0, 1]
    v   = eps - x_0                            (network output)
    x_0 = x_t - sigma * v

The ``timestep`` given to ``SD3Transformer2DModel`` is ``sigma * 1000``. All noise levels in
MuSD are *unshifted* (sigma = t / 1000); the SD3 shift is not applied anywhere.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Loading


def load_sd3_transformer(model_path: str, subfolder: Optional[str] = "transformer",
                         dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None):
    from diffusers import SD3Transformer2DModel  # pylint: disable=import-outside-toplevel

    kwargs = dict(torch_dtype=dtype)
    if subfolder:
        kwargs["subfolder"] = subfolder
    model = SD3Transformer2DModel.from_pretrained(model_path, **kwargs)
    return model.to(device) if device is not None else model


def load_sd3_vae(model_path: str, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None):
    from diffusers import AutoencoderKL  # pylint: disable=import-outside-toplevel

    vae = AutoencoderKL.from_pretrained(model_path, subfolder="vae", torch_dtype=dtype)
    if device is not None:
        vae = vae.to(device)
    return vae.eval().requires_grad_(False)


def truncate_sd3_transformer(transformer: nn.Module, keep_blocks: int) -> nn.Module:
    """Drop the blocks after ``keep_blocks`` and the output head (critic-only teacher)."""

    blocks = transformer.transformer_blocks
    keep_blocks = int(keep_blocks)
    if keep_blocks >= len(blocks):
        return transformer
    transformer.transformer_blocks = nn.ModuleList(list(blocks)[:keep_blocks])
    for name in ("norm_out", "proj_out"):
        if hasattr(transformer, name):
            setattr(transformer, name, None)
    return transformer


def sd3_hidden_size(transformer: nn.Module) -> int:
    inner_dim = getattr(transformer, "inner_dim", None)
    if isinstance(inner_dim, int):
        return inner_dim
    return int(transformer.config.num_attention_heads) * int(transformer.config.attention_head_dim)


def sd3_num_layers(transformer: nn.Module) -> int:
    return len(transformer.transformer_blocks)


# ----------------------------------------------------------------------------
# Flow-matching schedule


class FlowMatchSchedule:
    def __init__(self, shift: float = 3.0, num_train_timesteps: int = 1000,
                 sigma_min: float = 1e-3, sigma_max: float = 1.0):
        self.shift = float(shift)   # recorded in the student's config only; MuSD noise levels are unshifted
        self.num_train_timesteps = int(num_train_timesteps)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

    def clamp_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma.clamp(self.sigma_min, self.sigma_max)

    def sigma_to_timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma.flatten().float() * self.num_train_timesteps

    @staticmethod
    def add_noise(x_0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return (1.0 - sigma) * x_0 + sigma * noise

    @staticmethod
    def velocity_to_x0(x_t: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return x_t - sigma * velocity


def broadcast_sigma(sigma, batch_size: int, device, dtype=torch.float32) -> torch.Tensor:
    """A float or a tensor of any shape -> ``[B, 1, 1, 1]``."""

    if not torch.is_tensor(sigma):
        sigma = torch.full((batch_size,), float(sigma), device=device, dtype=dtype)
    sigma = sigma.to(device=device, dtype=dtype)
    if sigma.numel() == 1:
        sigma = sigma.reshape(1).expand(batch_size)
    return sigma.reshape(batch_size, 1, 1, 1)


# ----------------------------------------------------------------------------
# Teacher / student


class SD3Denoiser(nn.Module):
    """Velocity (or x0) prediction of a frozen SD3 transformer; used for the teacher CFG direction."""

    def __init__(self, transformer: nn.Module, schedule: Optional[FlowMatchSchedule] = None):
        super().__init__()
        self.transformer = transformer
        self.schedule = schedule or FlowMatchSchedule()

    def forward(self, x_t, sigma, prompt_embeds, pooled_projections, return_velocity: bool = False):
        sigma = broadcast_sigma(sigma, x_t.shape[0], x_t.device)
        timestep = self.schedule.sigma_to_timestep(sigma)
        dtype = next(self.transformer.parameters()).dtype
        velocity = self.transformer(
            hidden_states=x_t.to(dtype),
            encoder_hidden_states=prompt_embeds.to(dtype),
            pooled_projections=pooled_projections.to(dtype),
            timestep=timestep.to(dtype),
            return_dict=False,
        )[0].to(torch.float32)
        if return_velocity:
            return velocity
        return self.schedule.velocity_to_x0(x_t.to(torch.float32), velocity, sigma)


class SD3FewStepGenerator(nn.Module):
    """``G(x_s, s) = x_s - s * v(x_s, s)``: the student's x0 prediction at noise level ``s``.

    The few-step sampler (``musd.sampling.few_step_sample``) calls it at ``s = 1`` on pure noise and
    then at each later level on a re-noised copy of the previous output.
    """

    def __init__(self, transformer: nn.Module, init_sigma: float = 1.0,
                 schedule: Optional[FlowMatchSchedule] = None):
        super().__init__()
        self.transformer = transformer
        self.schedule = schedule or FlowMatchSchedule()
        self.init_sigma = float(init_sigma)
        self.in_channels = int(transformer.config.in_channels)
        self.img_channels = self.in_channels

    def enable_gradient_checkpointing(self):
        if hasattr(self.transformer, "enable_gradient_checkpointing"):
            self.transformer.enable_gradient_checkpointing()

    def forward(self, z, prompt_embeds, pooled_projections, sigma=None):
        batch_size = z.shape[0]
        sigma = broadcast_sigma(self.init_sigma if sigma is None else sigma, batch_size, z.device)
        timestep = self.schedule.sigma_to_timestep(sigma)
        # A no-op under the training autocast; needed for autocast-free inference on bf16 weights.
        dtype = next(self.transformer.parameters()).dtype
        velocity = self.transformer(
            hidden_states=z.to(dtype),
            encoder_hidden_states=prompt_embeds.to(dtype),
            pooled_projections=pooled_projections.to(dtype),
            timestep=timestep.to(dtype),
            return_dict=False,
        )[0]
        return self.schedule.velocity_to_x0(z.to(torch.float32), velocity.to(torch.float32), sigma)


# ----------------------------------------------------------------------------
# VAE latent scaling (SD3 uses both a shift and a scale)


def scale_sd3_latents(latents: torch.Tensor, config) -> torch.Tensor:
    shift = float(getattr(config, "shift_factor", 0.0) or 0.0)
    return (latents - shift) * float(config.scaling_factor)


def unscale_sd3_latents(latents: torch.Tensor, config) -> torch.Tensor:
    shift = float(getattr(config, "shift_factor", 0.0) or 0.0)
    return latents / float(config.scaling_factor) + shift


def encode_sd3_latents(vae, images: torch.Tensor, sample: bool = True) -> torch.Tensor:
    """Images in [-1, 1] -> scaled SD3 latents."""

    posterior = vae.encode(images.to(vae.dtype)).latent_dist
    latents = posterior.sample() if sample else posterior.mean
    return scale_sd3_latents(latents.float(), vae.config)


def decode_sd3_latents(vae, latents: torch.Tensor) -> torch.Tensor:
    images = vae.decode(unscale_sd3_latents(latents.float(), vae.config).to(vae.dtype)).sample
    return images.float().clamp(-1, 1)
