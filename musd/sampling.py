# Copyright (c) 2026, the MuSD authors.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE).

"""The few-step student's sampler, shared by training and inference.

With noise levels ``s_1 = 1 > s_2 > ... > s_K`` (MuSD: ``[1.0, 0.7]``)::

    x_1 = G(z, s_1)                                   z ~ N(0, I)
    x_j = G((1 - s_j) * sg(x_{j-1}) + s_j * n_j, s_j)  n_j ~ N(0, I), fresh at every step

``sg`` is stop-gradient. This is the stochastic flow-matching Euler step: diffusers'
``FlowMatchEulerDiscreteScheduler(stochastic_sampling=True, shift=1.0)`` with ``sigmas=[1.0, 0.7]``
runs the same recursion (see README).
"""

from __future__ import annotations

import torch


@torch.no_grad()
def next_input(x: torch.Tensor, s: float, generator=None) -> torch.Tensor:
    """Input of the next step at level ``s`` from the previous step's x0 prediction ``x``."""

    x = x.detach()
    if generator is None:
        return (1.0 - s) * x + s * torch.randn_like(x)
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=generator.device).to(x.device)
    return (1.0 - s) * x + s * noise


def few_step_sample(G, z, prompt_embeds, pooled, sigmas, k, amp_dtype=torch.bfloat16, amp_enabled=True,
                    return_state=False):
    """One draw of the first ``k`` steps. Only the last step is run with gradients enabled.

    ``return_state`` also returns the last step's input and noise level.
    """

    device = z.device
    x = inp = None
    for j in range(k):
        s = sigmas[j]
        inp = z if j == 0 else next_input(x, s)        # s_1 = 1: the first input is z itself
        ctx = torch.enable_grad() if j == k - 1 else torch.no_grad()
        with ctx, torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            x = G(inp, prompt_embeds, pooled, sigma=s)
        x = x.float()
    return (x, inp, sigmas[k - 1]) if return_state else x
