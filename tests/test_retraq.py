import math
from copy import deepcopy

import torch
from torch import nn

from retraq import RetraQConfig, build_target, calibrate_eta, fm_loss, improve, q_gradient, sample
from retraq.models import ChunkCritic, FlowActor


class AsymmetricField(nn.Module):
    def forward(self, x, t, obs):
        return torch.stack((2 * x[:, 1], -x[:, 0]), dim=1) + obs


class PrefixValue(nn.Module):
    def forward(self, obs, prefix):
        return 2 * prefix.sum(dim=1)


def test_forward_jvp_mixes_prefix_into_tail_and_stops_gradient():
    # At t=1/2, R(a) = [[.5, .5], [-.25, .5]] a + obs/2.
    a = torch.tensor([[2.0, 4.0]], requires_grad=True)
    obs = a.detach().clone()
    critic = PrefixValue()
    torch.testing.assert_close(q_gradient(critic, obs, a, 1), torch.tensor([[2.0, 0.0]]))
    target = build_target(AsymmetricField(), critic, obs, a, exec_dim=1, t_g=0.5, eta=0.4)
    torch.testing.assert_close(target, torch.tensor([[4.1, 3.3]]))
    assert not target.requires_grad
    assert a.grad is None


def test_calibration_excludes_retraction_offset_and_reports_unreachable_target():
    a = torch.tensor([[2.0, 4.0]])
    # At eta=.4 the improvement is [.1, -.2] even though R(a)-a is [2, -.5].
    args = (AsymmetricField(), PrefixValue(), a, a)
    result = calibrate_eta(*args, exec_dim=1, t_g=0.5, d_target=math.sqrt(0.05))
    assert result.converged and abs(result.eta - 0.4) < 1e-5
    limit = calibrate_eta(*args, exec_dim=1, t_g=0.5, d_target=1.0, bracket=(1e-6, 0.1))
    assert not limit.converged and limit.eta == 0.1


def test_distillation_and_masked_anchor_have_different_reductions():
    actions = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    zeros = torch.zeros_like(actions)
    args = (AsymmetricField(), zeros, actions, torch.zeros(2), zeros)
    torch.testing.assert_close(fm_loss(*args), torch.tensor(15.0))
    torch.testing.assert_close(fm_loss(*args, mask=mask), torch.tensor(14 / 3))


def test_multiple_rounds_change_only_actor():
    torch.manual_seed(12)
    obs, demos = torch.randn(12, 3), torch.randn(12, 4)
    mask = torch.ones_like(demos)
    mask[-3:, 2:] = 0
    actor = FlowActor(3, 4, hidden_dims=(16,)).eval().requires_grad_(False)
    reference = deepcopy(actor)
    critic = ChunkCritic(3, 2, hidden_dims=(16,))
    before = deepcopy(critic.state_dict())
    initial = deepcopy(reference.state_dict())
    cfg = RetraQConfig(outer_iterations=2, n_fm=3, n_bank=8, batch_size=4, steps=3)
    noise = torch.randn_like(demos)
    old = sample(actor, obs, noise, cfg.steps)
    result = improve(
        actor, critic, obs, demos, exec_dim=2, mask=mask, reference=reference, config=cfg
    )
    new = sample(actor, obs, noise, cfg.steps)
    assert result.converged and new.isfinite().all()
    assert not torch.allclose(old, new)
    for model, snapshot in [(reference, initial), (critic, before)]:
        torch.testing.assert_close(model.state_dict(), snapshot, rtol=0, atol=0)
        assert all(p.grad is None for p in model.parameters())


def test_euler_starts_at_noise_and_uses_left_endpoints():
    class TimeField(nn.Module):
        def forward(self, x, t, obs):
            return t[:, None] * obs

    noise = torch.tensor([[0.5, -1.0]])
    obs = torch.tensor([[2.0, 4.0]])
    # Two half-steps at t=0 and t=1/2 add obs/4 in total.
    torch.testing.assert_close(sample(TimeField(), obs, noise, 2), torch.tensor([[1.0, 0.0]]))


def test_default_reference_and_mask_match_explicit_frozen_bc_and_full_mask():
    torch.manual_seed(3)
    obs, demos = torch.randn(8, 3), torch.randn(8, 4)
    bc = FlowActor(3, 4, hidden_dims=(8,))
    critic = ChunkCritic(3, 4, hidden_dims=(8,))
    implicit, explicit = deepcopy(bc), deepcopy(bc)
    cfg = RetraQConfig(outer_iterations=2, n_fm=2, n_bank=6, batch_size=4, steps=2)
    result = improve(implicit, critic, obs, demos, exec_dim=4, config=cfg)
    expected = improve(
        explicit,
        critic,
        obs,
        demos,
        exec_dim=4,
        reference=bc,
        mask=torch.ones_like(demos),
        config=cfg,
    )
    assert result == expected
    torch.testing.assert_close(implicit.state_dict(), explicit.state_dict(), rtol=0, atol=0)
