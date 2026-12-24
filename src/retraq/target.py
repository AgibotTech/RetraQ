# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""RetraQ action targets in the noise-to-data time convention."""

import torch
from torch import Tensor, nn


def retract(reference: nn.Module, obs: Tensor, a: Tensor, t: float) -> Tensor:
    """Evaluate R_t(a) = t*a + (1-t)*v_BC(t*a, t, obs) at fixed observations."""
    if not 0 <= t <= 1:
        raise ValueError("t must lie in [0, 1]")
    if t == 1:
        return a.clone()
    x = t * a
    times = a.new_full((len(a),), t)
    return x + (1 - t) * reference(x, times, obs)


def project_vector(reference: nn.Module, obs: Tensor, a: Tensor, g: Tensor, t: float) -> Tensor:
    """Compute J_a R_t(a) g with the input scaling inside the differentiated map."""
    if a.shape != g.shape:
        raise ValueError("Each action needs one tangent of the same shape")
    _, projected = torch.func.jvp(lambda u: retract(reference, obs, u, t), (a,), (g,))
    return projected.detach()


@torch.enable_grad()
def q_gradient(critic: nn.Module, obs: Tensor, a: Tensor, exec_dim: int) -> Tensor:
    """Differentiate Q on the executed prefix. The unused suffix gets zero gradient."""
    if a.ndim != 2 or not 0 < exec_dim <= a.shape[1]:
        raise ValueError("exec_dim must select a nonempty prefix of a [B, D] action")
    chunk = a.detach().requires_grad_(True)
    values = critic(obs, chunk[:, :exec_dim])
    if values.shape not in ((len(a),), (len(a), 1)):
        raise ValueError("The critic must return one value per action")
    return torch.autograd.grad(values.sum(), chunk)[0].detach()


@torch.no_grad()
def direction(
    reference: nn.Module, critic: nn.Module, obs: Tensor, a: Tensor, exec_dim: int, t_g: float
) -> Tensor:
    """The full-chunk Jacobian can mix the prefix gradient into the suffix."""
    g_q = q_gradient(critic, obs, a, exec_dim)
    return project_vector(reference, obs, a, g_q, t_g)


@torch.no_grad()
def build_target(
    reference: nn.Module,
    critic: nn.Module,
    obs: Tensor,
    a: Tensor,
    *,
    exec_dim: int,
    t_g: float,
    eta: float,
) -> Tensor:
    """Return stop_gradient(R(a + eta * J_R(a) grad_a Q)) for one action batch."""
    g_geo = direction(reference, critic, obs, a, exec_dim, t_g)
    return retract(reference, obs, a + eta * g_geo, t_g).detach()
