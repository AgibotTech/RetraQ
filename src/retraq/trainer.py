# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""RetraQ policy improvement and shared flow distillation steps."""

import warnings
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .calibration import Calibration, calibrate_eta
from .flow import fm_loss, sample
from .target import build_target


@dataclass(frozen=True)
class RetraQConfig:
    """Defaults for the offline action-chunk update."""

    t_g: float = 0.9
    d_target: float = 0.05
    outer_iterations: int = 5
    n_bank: int = 4096
    n_fm: int = 400
    batch_size: int = 256
    lr: float = 1e-4
    lam_imp: float = 1.0
    lam_bc: float = 1.0
    steps: int = 64
    seed: int = 0

    def __post_init__(self):
        if min(self.outer_iterations, self.n_bank, self.n_fm, self.batch_size, self.steps) < 1:
            raise ValueError("Iteration counts, bank size and batch size must be positive")
        if not (0 < self.t_g <= 1 and self.d_target > 0 and self.lr > 0):
            raise ValueError("Expected 0 < t_g <= 1 and positive d_target and lr")
        if self.lam_imp <= 0 or self.lam_bc < 0:
            raise ValueError("Expected lam_imp > 0 and lam_bc >= 0")


def _frozen(model):
    return deepcopy(model).eval().requires_grad_(False)


def _sample_actions(actor, obs, width, cfg, rng):
    noise = torch.randn(len(obs), width, generator=rng, dtype=obs.dtype).to(obs.device)
    return sample(actor.eval(), obs, noise, cfg.steps)


def _calibrate(reference, critic, obs, actions, exec_dim, cfg, *, bracket=(1e-6, 1e2)):
    calibration = calibrate_eta(
        reference,
        critic,
        obs,
        actions,
        exec_dim=exec_dim,
        t_g=cfg.t_g,
        d_target=cfg.d_target,
        bracket=bracket,
    )
    if not calibration.converged or not calibration.monotone:
        warnings.warn(
            f"Check step calibration for d_target={cfg.d_target}: {calibration}",
            RuntimeWarning,
            stacklevel=3,
        )
    return calibration


def _distill(actor, states, targets, cfg, rng, bc_batch):
    """Fit one fixed bank of detached targets with a fresh Adam optimizer."""

    def loss(obs, actions, valid=None):
        z = torch.randn(actions.shape, generator=rng, dtype=actions.dtype).to(obs.device)
        t = torch.rand(len(obs), 1, generator=rng, dtype=actions.dtype).to(obs.device)
        return fm_loss(actor, obs, actions, t, z, mask=valid)

    actor.train().requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    for _ in range(cfg.n_fm):
        batch = torch.randint(len(states), (cfg.batch_size,), generator=rng).to(states.device)
        total = cfg.lam_imp * loss(states[batch], targets[batch])
        if cfg.lam_bc > 0:
            obs, demo, mask = bc_batch(batch)
            # Even without padding, BC averages over coordinates.
            valid = torch.ones_like(demo) if mask is None else mask
            total = total + cfg.lam_bc * loss(obs, demo, valid)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite flow matching loss")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()


def improve(
    actor: nn.Module,
    critic: nn.Module,
    obs: Tensor,
    demos: Tensor,
    *,
    exec_dim: int,
    mask: Tensor | None = None,
    reference: nn.Module | None = None,
    config: RetraQConfig | None = None,
) -> Calibration:
    """Distill RetraQ targets into actor in place and return the initial calibration.

    Each observation is paired with a flattened demonstration chunk. Only the
    first exec_dim coordinates enter the critic. An omitted mask marks the whole
    chunk valid for BC. Pass reference to keep the same BC policy across calls.
    """
    if obs.ndim != 2 or demos.ndim != 2 or len(obs) != len(demos) or not len(obs):
        raise ValueError("Expected aligned, nonempty [N, obs_dim] and [N, chunk_dim] tensors")
    if not 0 < exec_dim <= demos.shape[1]:
        raise ValueError("exec_dim must select a nonempty prefix of each demonstration")
    if mask is not None and mask.shape != demos.shape:
        raise ValueError("Expected a [N, chunk_dim] mask")
    if obs.device != demos.device or (mask is not None and mask.device != demos.device):
        raise ValueError("Input tensors must be on the same device")

    cfg = config or RetraQConfig()
    ref = _frozen(actor if reference is None else reference)
    q = _frozen(critic)
    obs, demos = obs.detach(), demos.detach()
    if mask is not None:
        mask = mask.detach()
    rng = torch.Generator().manual_seed(cfg.seed)
    device = demos.device

    def draw_bank():
        idx = torch.randperm(len(obs), generator=rng)[: cfg.n_bank].to(device)
        actions = _sample_actions(actor, obs[idx], demos.shape[1], cfg, rng)
        return idx, actions

    # Calibrate once on the initial policy in the offline-only API.
    cal_idx, cal_actions = draw_bank()
    calibration = _calibrate(ref, q, obs[cal_idx], cal_actions, exec_dim, cfg)

    for _ in range(cfg.outer_iterations):
        idx, actions = draw_bank()
        states = obs[idx]
        targets = build_target(
            ref, q, states, actions, exec_dim=exec_dim, t_g=cfg.t_g, eta=calibration.eta
        )

        def bc_batch(batch, indices=idx):
            rows = indices[batch]
            return obs[rows], demos[rows], None if mask is None else mask[rows]

        _distill(actor, states, targets, cfg, rng, bc_batch)

    return calibration
