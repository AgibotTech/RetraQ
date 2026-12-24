"""Exercise two RetraQ rounds with random networks and synthetic data on CPU."""

import torch

from retraq import RetraQConfig, improve, sample
from retraq.models import ChunkCritic, FlowActor


def main():
    torch.manual_seed(7)
    obs = torch.randn(64, 4)
    demos = torch.randn(64, 6)
    mask = torch.ones_like(demos)
    mask[-8:, 3:] = 0  # The last eight demonstrations have a padded suffix.

    # For training, initialize these networks with BC and critic weights.
    actor = FlowActor(obs_dim=4, action_dim=6, hidden_dims=(32, 32))
    critic = ChunkCritic(obs_dim=4, action_dim=3, hidden_dims=(32, 32))
    cfg = RetraQConfig(outer_iterations=2, n_fm=10, batch_size=16, steps=8)
    result = improve(actor, critic, obs, demos, exec_dim=3, mask=mask, config=cfg)
    print(f"eta={result.eta:.6f}  median displacement={result.achieved:.6f}")

    # The updated actor can now sample without the critic.
    action = sample(actor.eval(), obs[:1], torch.randn(1, 6), cfg.steps)
    print("Sampled chunk:", action.tolist())


if __name__ == "__main__":
    main()
