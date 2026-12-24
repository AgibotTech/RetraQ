# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Twin-Q temporal difference update shared by offline and online training."""

import torch
from torch import Tensor

from .models import TwinQ
from .replay import Transitions


def critic_step(
    critic: TwinQ,
    target: TwinQ,
    optimizer: torch.optim.Optimizer,
    batch: Transitions,
    next_actions: Tensor,
    *,
    gamma: float,
    tau: float,
) -> Tensor:
    """Update both heads, then Polyak-average the target. Use the explicit bootstrap mask."""
    with torch.no_grad():
        next_q = target(batch.next_obs, next_actions)
        y = batch.reward + gamma * batch.mask * next_q
    q1, q2 = critic.q_both(batch.obs, batch.action)
    if q1.shape != q2.shape or q1.shape != y.shape or y.shape != (len(batch.obs),):
        raise ValueError("Both Q heads and TD targets must have shape [B]")
    loss = 0.5 * ((q1 - y).square().mean() + (q2 - y).square().mean())
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite TD loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        for slow, live in zip(target.parameters(), critic.parameters(), strict=True):
            slow.mul_(1 - tau).add_(tau * live)
        for slow, live in zip(target.buffers(), critic.buffers(), strict=True):
            slow.copy_(live)
    return loss.detach()
