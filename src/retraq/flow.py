# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Euler sampling and flow matching, from noise at t=0 to actions at t=1."""

import torch
from torch import Tensor, nn


@torch.no_grad()
def sample(actor: nn.Module, obs: Tensor, noise: Tensor, steps: int = 64) -> Tensor:
    """Left-endpoint Euler integration with explicit initial noise."""
    if steps < 1:
        raise ValueError("steps must be positive")
    x = noise.clone()
    dt = 1.0 / steps
    for i in range(steps):
        t = x.new_full((len(x),), i * dt)
        x = x + dt * actor(x, t, obs)
    return x


def fm_loss(
    actor: nn.Module,
    obs: Tensor,
    action: Tensor,
    t: Tensor,
    noise: Tensor,
    *,
    mask: Tensor | None = None,
) -> Tensor:
    """Sum per chunk for improvement, average over valid coordinates for BC."""
    t = t.reshape(len(action), 1)
    x = t * action + (1 - t) * noise
    error = (actor(x, t.flatten(), obs) - (action - noise)).square()
    if mask is None:
        return error.sum(dim=-1).mean()
    if mask.shape != action.shape:
        raise ValueError("The BC mask must have one entry per action coordinate")
    return (error * mask).sum() / mask.sum().clamp_min(1)
