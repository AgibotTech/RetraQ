"""Learn to drive a scalar state toward zero. No simulator or dataset required."""

import torch

from retraq import OnlineConfig, RetraQConfig, Transitions, fm_loss, offline_to_online
from retraq.models import FlowActor, TwinQ


def collect(act, n):
    """Run the supplied policy. Each episode ends after eight decisions."""
    rows = []
    for step in range(n):
        if step % 8 == 0:
            state = torch.rand(1, 1) * 2 - 1
        action = act(state)
        next_state = 0.9 * state + 0.3 * action
        reward = -next_state.square().flatten()
        mask = torch.tensor([step % 8 != 7])
        rows.append((state, action, reward, next_state, mask))
        state = next_state
    return Transitions(*(torch.cat(column) for column in zip(*rows, strict=True)))


def main():
    torch.manual_seed(7)

    # Build demonstrations and a separate bank of calibration observations.
    def behavior(s):
        return (-s + 0.2 * torch.randn_like(s)).clamp(-1, 1)

    offline = collect(behavior, 128)
    held_out = collect(behavior, 32).obs
    actor = FlowActor(obs_dim=1, action_dim=1, hidden_dims=(32, 32))
    critic = TwinQ(obs_dim=1, action_dim=1, hidden_dims=(32, 32))

    # In a real run, load a pretrained BC policy here.
    opt = torch.optim.Adam(actor.parameters(), lr=0.003)
    for _ in range(100):
        t = torch.rand(len(offline.obs))
        noise = torch.randn_like(offline.action)
        loss = fm_loss(actor, offline.obs, offline.action, t, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    cfg = OnlineConfig(
        policy=RetraQConfig(
            outer_iterations=1, steps=8, n_bank=48, n_fm=10, batch_size=16, lam_bc=0
        ),
        offline_critic_steps=50,
        blocks=2,
        collect_steps=32,
        critic_steps=20,
        critic_batch_size=32,
        capacity=64,
    )
    history = offline_to_online(
        actor, critic, offline, collect, calibration_obs=held_out, config=cfg
    )
    for row in history:
        print(
            f"block={row.block}  online transitions={row.transitions}  "
            f"TD loss={row.td_loss:.5f}  eta={row.calibration.eta:.5f}"
        )


if __name__ == "__main__":
    main()
