# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# Copyright 2026 Phase A VINE Flow-Time Credit Assignment Diagnostic.
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Optional reference models for flattened action chunks."""

import math

import torch
from torch import Tensor, nn

__all__ = ["ChunkCritic", "FlowActor", "TwinQ"]


def _mlp(input_dim, hidden_dims, output_dim, activation, layer_norm=False):
    act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}[activation]
    layers = []
    for width in hidden_dims:
        layers.extend([nn.Linear(input_dim, width), act()])
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class _ObservationModel(nn.Module):
    """Store the observation normalization alongside the network weights."""

    def __init__(self, obs_dim, obs_mean, obs_std):
        super().__init__()
        mean, std = torch.zeros(obs_dim), torch.ones(obs_dim)
        if obs_mean is not None or obs_std is not None:
            if obs_mean is None or obs_std is None:
                raise ValueError("Provide both obs_mean and obs_std")
            mean.copy_(torch.as_tensor(obs_mean).reshape(obs_dim))
            std.copy_(torch.as_tensor(obs_std).reshape(obs_dim))
            if not (mean.isfinite().all() and std.isfinite().all() and (std > 0).all()):
                raise ValueError("Observation statistics must be finite with positive std")
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std)

    def normalize(self, obs):
        return (obs - self.obs_mean) / self.obs_std


def _time_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding with geometrically spaced frequencies from 1 to 1000."""
    if t.dtype not in (torch.float32, torch.float64):
        t = t.float()
    half = dim // 2
    exponents = torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
    freqs = torch.exp(exponents * math.log(1000.0))
    angles = t.reshape(-1, 1) * freqs * (2.0 * math.pi)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class FlowActor(_ObservationModel):
    """State-conditioned velocity field over an entire predicted chunk."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        time_embed_dim: int = 32,
        hidden_dims=(512, 512, 512, 512),
        activation="gelu",
        obs_mean=None,
        obs_std=None,
    ):
        super().__init__(obs_dim, obs_mean, obs_std)
        if time_embed_dim < 2 or time_embed_dim % 2:
            raise ValueError("time_embed_dim must be positive and even")
        self.time_embed_dim = time_embed_dim
        self.net = _mlp(obs_dim + action_dim + time_embed_dim, hidden_dims, action_dim, activation)

    def forward(self, x: Tensor, t: Tensor, obs: Tensor) -> Tensor:
        embedding = _time_embedding(t, self.time_embed_dim).to(x.dtype)
        return self.net(torch.cat([self.normalize(obs), x, embedding], dim=-1))


class TwinQ(_ObservationModel):
    """Two unrestricted Q heads for TD learning, averaged for policy guidance."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims=(512, 512, 512),
        activation="gelu",
        layer_norm=True,
        obs_mean=None,
        obs_std=None,
    ):
        super().__init__(obs_dim, obs_mean, obs_std)
        self.q1 = _mlp(obs_dim + action_dim, hidden_dims, 1, activation, layer_norm)
        self.q2 = _mlp(obs_dim + action_dim, hidden_dims, 1, activation, layer_norm)

    def q_both(self, obs: Tensor, prefix: Tensor) -> tuple[Tensor, Tensor]:
        inputs = torch.cat([self.normalize(obs), prefix], dim=-1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)

    def forward(self, obs: Tensor, prefix: Tensor) -> Tensor:
        q1, q2 = self.q_both(obs, prefix)
        return (q1 + q2) * 0.5


class ChunkCritic(TwinQ):
    """Mean of two bounded Q heads for discounted success labels."""

    def q_both(self, obs: Tensor, prefix: Tensor) -> tuple[Tensor, Tensor]:
        q1, q2 = super().q_both(obs, prefix)
        return q1.sigmoid(), q2.sigmoid()
