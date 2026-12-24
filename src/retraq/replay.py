# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Offline transitions and a bounded ring of online transitions."""

from typing import NamedTuple

import torch
from torch import Tensor


class Transitions(NamedTuple):
    """Executed actions and scalar rewards/bootstrapping masks, one row per decision."""

    obs: Tensor
    action: Tensor
    reward: Tensor
    next_obs: Tensor
    mask: Tensor


def _validate(batch: Transitions) -> Transitions:
    s, a, r, next_s, mask = batch
    if s.ndim != 2 or a.ndim != 2 or not len(s) or not s.shape[1] or not a.shape[1]:
        raise ValueError("Expected nonempty [N, O] observations and [N, E] actions")
    if len(a) != len(s) or next_s.shape != s.shape or r.shape != (len(s),) or mask.shape != r.shape:
        raise ValueError("Align each transition with one scalar reward and bootstrap mask [N]")
    if not s.is_floating_point() or any(x.dtype != s.dtype for x in (next_s, a, r)):
        raise ValueError("Observations, actions and rewards must have a common floating dtype")
    if any(x.device != s.device for x in batch):
        raise ValueError("Transition tensors must share a device")
    if not ((mask >= 0) & (mask <= 1)).all():
        raise ValueError("Bootstrap masks must be in [0, 1]")
    if not all(x.isfinite().all() for x in (s, a, r, next_s)):
        raise ValueError("Transitions must be finite")
    return Transitions(
        s.detach(), a.detach(), r.detach(), next_s.detach(), mask.detach().to(s.dtype)
    )


class MixedReplay:
    """Read offline data without modifying it. Only online data can be evicted."""

    def __init__(self, offline: Transitions, capacity: int):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.offline = _validate(offline)
        self.capacity = capacity
        self._online = Transitions(*(x.new_empty((capacity, *x.shape[1:])) for x in self.offline))
        self._pos = self.size = 0

    def extend(self, batch: Transitions) -> None:
        batch = _validate(batch)
        for src, dst in zip(batch, self._online, strict=True):
            if src.shape[1:] != dst.shape[1:] or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError("Online transitions must match the offline format")
        n = min(self.capacity, len(batch.obs))
        slots = (torch.arange(n, device=batch.obs.device) + self._pos) % self.capacity
        for src, dst in zip(batch, self._online, strict=True):
            dst[slots] = src[-n:]
        self._pos = (self._pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int, online_fraction: float, rng: torch.Generator) -> Transitions:
        """Draw TD minibatches with replacement, using only offline data before collection."""
        if n < 1 or not 0 <= online_fraction <= 1:
            raise ValueError("Invalid minibatch size or online fraction")
        count = round(n * online_fraction) if self.size else 0
        device = self.offline.obs.device
        i = torch.randint(len(self.offline.obs), (n - count,), generator=rng).to(device)
        if not count:
            return Transitions(*(x[i] for x in self.offline))
        j = torch.randint(self.size, (count,), generator=rng).to(device)
        pairs = zip(self.offline, self._online, strict=True)
        return Transitions(*(torch.cat((off[i], on[j])) for off, on in pairs))

    def actor_states(self, n: int, recent_fraction: float, rng: torch.Generator) -> Tensor:
        """Mix the most recent online states with a random subset of offline states."""
        if n < 1 or not 0 <= recent_fraction <= 1:
            raise ValueError("Invalid bank size or recent fraction")
        obs = self.offline.obs
        count = min(round(n * recent_fraction), self.size)
        recent = (torch.arange(count, device=obs.device) + self._pos - count) % self.capacity
        idx = torch.randperm(len(obs), generator=rng)[: n - count].to(obs.device)
        return torch.cat((self._online.obs[recent], obs[idx]))
