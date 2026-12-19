# Copyright (c) 2024, Mingyuan Zhou. All rights reserved.
# Modifications copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""MuSD objectives: the adversarial critic/generator losses and the teacher CFG pull.

Noise levels for the critic are drawn in timestep space, ``t = t_min + floor(u * (t_max - t_min + 1))``
with ``u ~ Beta(a, b)`` (or uniform / logit-normal), and ``sigma = t / 1000`` -- no SD3 shift.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from .networks import FlowMatchSchedule


class MuSDLoss:
    def __init__(self, shift: float = 3.0, critic_sigma_mode: str = "beta", critic_beta_alpha: float = 1.0,
                 critic_beta_beta: float = 3.0, critic_logit_mean: float = 0.0, critic_logit_std: float = 1.0,
                 critic_t_min: int = 10, critic_t_max: int = 999, critic_loss_type: str = "hinge"):
        self.schedule = FlowMatchSchedule(shift=shift)
        self.critic_sigma_mode = str(critic_sigma_mode)
        if self.critic_sigma_mode not in ("beta", "uniform", "logitnormal"):
            raise ValueError(f"Unsupported critic_sigma_mode '{self.critic_sigma_mode}'.")
        self.critic_beta_alpha = float(critic_beta_alpha)
        self.critic_beta_beta = float(critic_beta_beta)
        self.critic_logit_mean = float(critic_logit_mean)
        self.critic_logit_std = float(critic_logit_std)
        self.critic_t_min = int(critic_t_min)
        self.critic_t_max = int(critic_t_max)
        if not 0 <= self.critic_t_min <= self.critic_t_max < self.schedule.num_train_timesteps:
            raise ValueError(f"Bad critic timestep range [{self.critic_t_min}, {self.critic_t_max}].")
        self.critic_loss_type = str(critic_loss_type)
        if self.critic_loss_type not in ("hinge", "bce"):
            raise ValueError(f"Unsupported critic_loss_type '{self.critic_loss_type}' (hinge | bce).")

    # ------------------------------------------------------------------ noise levels

    def sample_critic_t(self, batch_size: int, device, t_range: Optional[tuple] = None) -> torch.Tensor:
        t_min, t_max = (self.critic_t_min, self.critic_t_max) if t_range is None else (int(t_range[0]), int(t_range[1]))
        if not 0 <= t_min <= t_max < self.schedule.num_train_timesteps:
            raise ValueError(f"Bad critic timestep range [{t_min}, {t_max}].")
        n_t = t_max - t_min + 1
        if self.critic_sigma_mode == "uniform":
            return torch.randint(t_min, t_max + 1, (batch_size,), device=device, dtype=torch.long)
        if self.critic_sigma_mode == "beta":
            alpha = torch.tensor(self.critic_beta_alpha, device=device)
            beta = torch.tensor(self.critic_beta_beta, device=device)
            u = torch.distributions.Beta(alpha, beta).sample((batch_size,))
        else:
            u = torch.sigmoid(self.critic_logit_mean + self.critic_logit_std * torch.randn(batch_size, device=device))
        t = t_min + torch.floor(u * n_t).long()
        return t.clamp(t_min, t_max)

    def sample_critic_sigma(self, batch_size: int, device, t_range: Optional[tuple] = None) -> torch.Tensor:
        """``[B, 1, 1, 1]`` noise levels; ``t_range`` overrides ``[critic_t_min, critic_t_max]`` (per step)."""

        t = self.sample_critic_t(batch_size, device, t_range=t_range)
        sigma = t.float().reshape(batch_size, 1, 1, 1) / self.schedule.num_train_timesteps
        return self.schedule.clamp_sigma(sigma)

    # ------------------------------------------------------------------ surrogates

    def _pos_loss(self, D):
        return F.relu(1.0 - D) if self.critic_loss_type == "hinge" else F.softplus(-D)

    def _neg_loss(self, D):
        return F.relu(1.0 + D) if self.critic_loss_type == "hinge" else F.softplus(D)

    def _gen_loss(self, D):
        return -D if self.critic_loss_type == "hinge" else F.softplus(-D)

    # ------------------------------------------------------------------ losses

    def critic_loss(self, critic, real_latents, fake_latents, prompt_embeds, pooled_projections,
                    branch_weights: Dict[str, float], step_index: Optional[int] = None,
                    critic_t_range: Optional[tuple] = None):
        """Real vs fake on the same captions and the same noise level; one critic call for both.

        ``step_index`` (1-based): the generator step the fakes came from; reals are scored under
        the same step embedding. Returns ``(loss, branch_stats)``.
        """

        device = real_latents.device
        batch_size = real_latents.shape[0]
        fake_latents = fake_latents.to(device)
        sigma = self.sample_critic_sigma(batch_size, device, t_range=critic_t_range)
        x_t_real = self.schedule.add_noise(real_latents, torch.randn_like(real_latents), sigma)
        x_t_fake = self.schedule.add_noise(fake_latents, torch.randn_like(fake_latents), sigma)

        kw = {}
        if step_index is not None:
            kw["step"] = torch.full((2 * batch_size,), int(step_index) - 1, device=device, dtype=torch.long)
        D_both = critic(torch.cat([x_t_real, x_t_fake]), torch.cat([sigma, sigma]),
                        torch.cat([prompt_embeds, prompt_embeds]), torch.cat([pooled_projections, pooled_projections]),
                        allow_input_grad=False, **kw)
        D_real = {k: v[:batch_size] for k, v in D_both.items()}
        D_fake = {k: v[batch_size:2 * batch_size] for k, v in D_both.items()}

        loss = torch.zeros([], device=device)
        branch_stats = {}
        for k, w in branch_weights.items():
            if k not in D_real:
                continue
            loss_k = float(w) * (self._pos_loss(D_real[k]).mean() + self._neg_loss(D_fake[k]).mean())
            loss = loss + loss_k
            d_real, d_fake = D_real[k].detach(), D_fake[k].detach()
            branch_stats[k] = {"loss": loss_k.detach(), "D_real_mean": d_real.mean(), "D_fake_mean": d_fake.mean(),
                               "margin": d_real.mean() - d_fake.mean()}
            if self.critic_loss_type == "bce":
                # At the BCE optimum D = log(p_real / p_fake): both should sit near 1.
                branch_stats[k]["calib_fake"] = d_fake.clamp(max=20.0).exp().mean()
                branch_stats[k]["calib_real"] = (-d_real).clamp(max=20.0).exp().mean()
        return loss, branch_stats

    def generator_loss(self, critic, fake_latents, prompt_embeds, pooled_projections,
                       branch_weights: Dict[str, float], step_index: Optional[int] = None,
                       critic_t_range: Optional[tuple] = None):
        """``sum_k w_k * mean(-D_k)`` (hinge) on noised fakes, with the graph kept through the teacher."""

        device = fake_latents.device
        batch_size = fake_latents.shape[0]
        sigma = self.sample_critic_sigma(batch_size, device, t_range=critic_t_range)
        noise = torch.randn_like(fake_latents)
        x_t_fake = self.schedule.add_noise(fake_latents, noise, sigma)
        kw = {}
        if step_index is not None:
            kw["step"] = torch.full((batch_size,), int(step_index) - 1, device=device, dtype=torch.long)
        D_fake = critic(x_t_fake, sigma, prompt_embeds, pooled_projections, allow_input_grad=True, **kw)
        loss = torch.zeros([], device=device)
        for k, w in branch_weights.items():
            if k in D_fake:
                loss = loss + float(w) * self._gen_loss(D_fake[k]).mean()
        return loss

    @torch.no_grad()
    def teacher_cfg_direction(self, teacher, fake_latents, prompt_embeds, pooled_projections,
                              null_prompt_embeds, null_pooled_projections, t_range: tuple = (500, 980)):
        """The frozen teacher's classifier-free-guidance direction at the fakes.

        ``x_t = (1-s) x0 + s eps`` with ``t ~ U{t_range}``, ``s = t/1000``; the teacher's velocities with
        and without the caption give ``d = x0_hat(x_t, c) - x0_hat(x_t, empty) = -s (v_c - v_0)``.
        Returns ``(d, score)``; ``score`` is the teacher's diffusion-classifier estimate of
        ``log p(c | x_t)`` (up to weighting), for logging only.
        """

        b = fake_latents.shape[0]
        dev = fake_latents.device
        t = torch.randint(int(t_range[0]), int(t_range[1]) + 1, (b,), device=dev)
        sigma = self.schedule.clamp_sigma(t.float().view(b, 1, 1, 1) / self.schedule.num_train_timesteps)
        x0 = fake_latents.detach().float()
        eps = torch.randn_like(x0)
        x_t = (1.0 - sigma) * x0 + sigma * eps
        npe, npo = broadcast_null_cond(null_prompt_embeds, null_pooled_projections, b)
        v = teacher(torch.cat([x_t, x_t]), torch.cat([sigma, sigma]),
                    torch.cat([prompt_embeds, npe.to(prompt_embeds.dtype)]),
                    torch.cat([pooled_projections, npo.to(pooled_projections.dtype)]),
                    return_velocity=True).float()
        v_c, v_0 = v.chunk(2)
        d = -sigma * (v_c - v_0)
        eps_c = x_t + (1.0 - sigma) * v_c
        eps_0 = x_t + (1.0 - sigma) * v_0
        score = ((eps - eps_0) ** 2).flatten(1).sum(1) - ((eps - eps_c) ** 2).flatten(1).sum(1)
        return d, score


def make_branch_weights(feature_layers: Sequence[int], scales: int, final_weight: float = 1.0,
                        layer_weight: float = 1.0) -> Dict[str, float]:
    """Weights keyed exactly as ``MRDHeads`` names its outputs (``final`` first)."""

    weights = {"final": float(final_weight)}
    for layer in feature_layers:
        for s in range(scales):
            weights[f"layer{int(layer)}_s{s}"] = float(layer_weight)
    return weights


def make_cfg_hook(direction: torch.Tensor, weight: float, stats: Optional[dict] = None):
    """Gradient hook on the fakes: ``g -> g - weight * |g_b| * d_b / |d_b|`` per sample ``b``.

    The pull along the teacher's CFG direction ``d`` has ``weight`` times the norm of the adversarial
    gradient already arriving at each sample, whatever the loss scale. ``stats['cos']`` gets the mean
    cosine between the adversarial descent direction ``-g`` and ``d``.
    """

    d_unit = direction.float()
    d_unit = d_unit / d_unit.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, *([1] * (d_unit.dim() - 1)))

    def hook(g):
        g32 = g.float()
        gn = g32.flatten(1).norm(dim=1).view(-1, *([1] * (g32.dim() - 1)))
        if stats is not None:
            stats["cos"] = ((-g32 * d_unit).flatten(1).sum(1) / gn.flatten().clamp_min(1e-20)).mean().detach()
        return (g32 - float(weight) * gn * d_unit).to(g.dtype)

    return hook


def broadcast_null_cond(null_prompt_embeds, null_pooled, batch_size: int):
    if null_prompt_embeds.shape[0] == 1 and batch_size > 1:
        null_prompt_embeds = null_prompt_embeds.expand(batch_size, -1, -1)
        null_pooled = null_pooled.expand(batch_size, -1)
    return null_prompt_embeds, null_pooled
