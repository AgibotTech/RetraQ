# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Offline critic fitting, RetraQ distillation and block-wise online learning."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from .calibration import Calibration
from .critic import critic_step
from .models import TwinQ
from .replay import MixedReplay, Transitions
from .target import build_target
from .trainer import RetraQConfig, _calibrate, _distill, _frozen, _sample_actions


@dataclass(frozen=True)
class OnlineConfig:
    """Budgets count transitions and gradient updates. One action chunk is one decision."""

    policy: RetraQConfig = field(
        default_factory=lambda: RetraQConfig(outer_iterations=1, lam_bc=0.0)
    )
    offline_critic_steps: int = 1000
    blocks: int = 10
    collect_steps: int = 256
    critic_steps: int = 256
    critic_batch_size: int = 256
    critic_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    capacity: int = 100_000
    online_fraction: float = 0.5
    recent_fraction: float = 0.5
    action_limit: float | None = 1.0

    def __post_init__(self):
        if min(self.blocks, self.collect_steps, self.critic_steps, self.critic_batch_size) < 1:
            raise ValueError("Block, collection, update and minibatch counts must be positive")
        if self.offline_critic_steps < 0 or self.capacity < 1 or self.critic_lr <= 0:
            raise ValueError("Invalid offline step count, replay capacity or critic learning rate")
        if not (0 <= self.gamma <= 1 and 0 < self.tau <= 1):
            raise ValueError("Expected gamma in [0, 1] and tau in (0, 1]")
        if not (0 <= self.online_fraction <= 1 and 0 <= self.recent_fraction <= 1):
            raise ValueError("Replay fractions must be in [0, 1]")
        if self.action_limit is not None and self.action_limit <= 0:
            raise ValueError("action_limit must be positive or None")


@dataclass(frozen=True)
class BlockResult:
    """Block zero records offline initialization. Later blocks report cumulative collection."""

    block: int
    transitions: int
    td_loss: float | None
    calibration: Calibration


def offline_to_online(
    actor: nn.Module,
    critic: TwinQ,
    offline: Transitions,
    collect: Callable[[Callable[[Tensor], Tensor], int], Transitions],
    *,
    calibration_obs: Tensor,
    config: OnlineConfig | None = None,
    reference: nn.Module | None = None,
    chunk_dim: int | None = None,
    demos: Tensor | None = None,
    demo_mask: Tensor | None = None,
) -> list[BlockResult]:
    """Update actor and critic in place. Start from a BC actor and a fixed held-out state bank.

    collect(act, n) interacts with the environment for n decisions. act takes a batch of
    observations and returns the executed action prefix, clipped to the configured range.
    For chunked actions, gamma is the discount per decision. Supply full, aligned demos
    if using a BC anchor when the executed prefix is shorter than the prediction.
    """
    cfg = config or OnlineConfig()
    policy = cfg.policy
    replay = MixedReplay(offline, cfg.capacity)
    obs = replay.offline.obs
    exec_dim = offline.action.shape[1]
    width = exec_dim if chunk_dim is None else chunk_dim
    if width < exec_dim:
        raise ValueError("chunk_dim must cover the executed prefix")
    if (
        calibration_obs.ndim != 2
        or not len(calibration_obs)
        or calibration_obs.shape[1] != obs.shape[1]
        or calibration_obs.device != obs.device
        or calibration_obs.dtype != obs.dtype
        or not calibration_obs.isfinite().all()
    ):
        raise ValueError(
            "Provide a nonempty held-out calibration batch matching offline observations"
        )
    cal_obs = calibration_obs.detach().clone()
    demos = replay.offline.action if demos is None else demos.detach()
    if policy.lam_bc and (
        demos.shape != (len(obs), width) or demos.device != obs.device or demos.dtype != obs.dtype
    ):
        raise ValueError("BC requires full demonstrations [N, chunk_dim] aligned with offline.obs")
    if demo_mask is not None:
        if demo_mask.shape != demos.shape or demo_mask.device != obs.device:
            raise ValueError("demo_mask must match demos")
        demo_mask = demo_mask.detach()

    ref = _frozen(actor if reference is None else reference)
    rng = torch.Generator().manual_seed(policy.seed)
    rollout_rng = torch.Generator().manual_seed((rng.initial_seed() + 1) % (2**64))

    def act(states, generator=rollout_rng):
        actions = _sample_actions(actor, states, width, policy, generator)[:, :exec_dim]
        if cfg.action_limit is not None:
            actions = actions.clamp(-cfg.action_limit, cfg.action_limit)
        return actions

    def refresh(steps, optimizer):
        critic.train()
        total = obs.new_zeros((), dtype=torch.float32)
        for _ in range(steps):
            batch = replay.sample(cfg.critic_batch_size, cfg.online_fraction, rng)
            next_actions = act(batch.next_obs, rng)
            total += critic_step(
                critic, target, optimizer, batch, next_actions, gamma=cfg.gamma, tau=cfg.tau
            )
        critic.eval()
        return float(total / steps) if steps else None

    def bc_batch(batch):
        # Policy rollouts have no expert labels. Draw BC pairs only from demonstrations.
        idx = torch.randint(len(obs), (len(batch),), generator=rng).to(obs.device)
        return obs[idx], demos[idx], None if demo_mask is None else demo_mask[idx]

    def actor_block(snapshot):
        # Fixed validation states, fresh current-policy actions and a new eta per block.
        actions = _sample_actions(actor, cal_obs, width, policy, rng)
        # Unbounded Q values use the wider step search of the online protocol.
        cal = _calibrate(ref, snapshot, cal_obs, actions, exec_dim, policy, bracket=(1e-6, 1e8))
        states = replay.actor_states(policy.n_bank, cfg.recent_fraction, rng)
        actions = _sample_actions(actor, states, width, policy, rng)
        targets = build_target(
            ref, snapshot, states, actions, exec_dim=exec_dim, t_g=policy.t_g, eta=cal.eta
        )
        _distill(actor, states, targets, policy, rng, bc_batch)
        actor.eval()
        return cal

    critic.requires_grad_(True)
    target = _frozen(critic)
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    offline_loss = refresh(cfg.offline_critic_steps, optimizer)
    snapshot = _frozen(critic)
    for _ in range(policy.outer_iterations):
        cal = actor_block(snapshot)
    history = [BlockResult(0, 0, offline_loss, cal)]

    # Warm-start the online target from the fitted critic. Keep Adam and the target
    # across online blocks, independently of the frozen snapshot used for guidance.
    target.load_state_dict(critic.state_dict())
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    for block in range(1, cfg.blocks + 1):
        transitions = collect(act, cfg.collect_steps)
        if len(transitions.obs) != cfg.collect_steps:
            raise ValueError("collect must return exactly collect_steps transitions")
        replay.extend(transitions)
        loss = refresh(cfg.critic_steps, optimizer)
        snapshot = _frozen(critic)
        cal = actor_block(snapshot)
        history.append(BlockResult(block, block * cfg.collect_steps, loss, cal))
    return history
