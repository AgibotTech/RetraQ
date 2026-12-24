from copy import deepcopy

import pytest
import torch

from retraq import MixedReplay, OnlineConfig, RetraQConfig, Transitions, offline_to_online, online
from retraq.critic import critic_step
from retraq.models import FlowActor, TwinQ


def transitions(start, n):
    x = torch.arange(start, start + n, dtype=torch.float32)
    return Transitions(x[:, None], -x[:, None], -x, (x + 1)[:, None], torch.ones(n))


def test_ring_wrap_and_mixed_sampling_preserve_offline_pairs():
    offline = transitions(0, 6)
    replay = MixedReplay(offline, capacity=4)
    rng = torch.Generator().manual_seed(0)
    assert replay.sample(10, 1, rng).obs.max() < 6
    replay.extend(transitions(10, 3))
    replay.extend(transitions(13, 3))
    assert replay.size == 4
    assert replay.actor_states(4, 1, rng).flatten().tolist() == [12, 13, 14, 15]
    batch = replay.sample(8, 0.25, rng)
    assert (batch.obs < 6).sum() == 6 and (batch.obs >= 12).sum() == 2
    torch.testing.assert_close(batch.next_obs, batch.obs + 1)
    torch.testing.assert_close(batch.action, -batch.obs)
    replay.extend(transitions(20, 7))
    bank = replay.actor_states(6, 0.5, rng)
    assert bank[:3].flatten().tolist() == [24, 25, 26]
    assert bank[3:].max() < 6
    torch.testing.assert_close(offline, transitions(0, 6))


def test_replay_rejects_broadcasting_and_invalid_bootstrap_masks():
    batch = transitions(0, 4)
    replay = MixedReplay(batch, 4)
    for mask in (torch.ones(4, 1), torch.tensor([1.0, -1.0, 1.0, 0.0])):
        with pytest.raises(ValueError, match="mask"):
            replay.extend(batch._replace(mask=mask))
    with pytest.raises(ValueError, match="format"):
        replay.extend(batch._replace(action=torch.ones(4, 2)))
    assert replay.size == 0


def test_td_uses_bootstrap_mask_mean_of_both_heads_and_polyak_update():
    critic = TwinQ(1, 1, hidden_dims=())
    for p in critic.parameters():
        torch.nn.init.zeros_(p)
    target = deepcopy(critic)
    torch.nn.init.constant_(target.q1[0].bias, -2)
    torch.nn.init.constant_(target.q2[0].bias, -6)
    batch = transitions(1, 2)._replace(mask=torch.tensor([0.0, 1.0]))
    next_actions = torch.zeros(2, 1, requires_grad=True)
    opt = torch.optim.SGD(critic.parameters(), lr=0.1)
    loss = critic_step(critic, target, opt, batch, next_actions, gamma=0.5, tau=0.25)
    # Targets are -1 and -2 + 0.5*(-4) = -4. Both initial predictions are zero.
    assert loss.item() == 8.5
    assert next_actions.grad is None and all(p.grad is None for p in target.parameters())
    for head, slow, initial in [(critic.q1, target.q1, -2), (critic.q2, target.q2, -6)]:
        assert head[0].bias.item() == pytest.approx(-0.25)
        assert slow[0].bias.item() == pytest.approx(0.75 * initial + 0.25 * -0.25)


def test_online_blocks_recalibrate_on_fixed_states_and_update_only_live_models(monkeypatch):
    torch.manual_seed(10)
    actor = FlowActor(1, 2, hidden_dims=(8,))
    critic = TwinQ(1, 1, hidden_dims=(8,), layer_norm=False)
    bc = deepcopy(actor)
    initial = deepcopy(bc.state_dict())
    initial_q = deepcopy(critic.state_dict())
    offline = transitions(0, 8)
    held_out = torch.randn(4, 1)
    demos = torch.cat((offline.action, offline.action), dim=1)
    mask = torch.ones_like(demos)
    mask[-1, 1] = 0
    cfg = OnlineConfig(
        policy=RetraQConfig(outer_iterations=1, n_bank=4, n_fm=2, batch_size=4, steps=2),
        offline_critic_steps=2,
        blocks=2,
        collect_steps=3,
        critic_steps=2,
        critic_batch_size=4,
        capacity=4,
        action_limit=0.2,
    )
    events = []
    snapshots = []
    calibrate = online._calibrate
    distill = online._distill

    def check_calibration(ref, snapshot, states, *args, **kwargs):
        events.append("calibrate")
        torch.testing.assert_close(ref.state_dict(), initial)
        torch.testing.assert_close(states, held_out)
        torch.testing.assert_close(snapshot.state_dict(), critic.state_dict())
        assert all(not p.requires_grad for model in (ref, snapshot) for p in model.parameters())
        snapshots.append((snapshot, deepcopy(snapshot.state_dict())))
        return calibrate(ref, snapshot, states, *args, **kwargs)

    def check_distillation(model, states, targets, policy, rng, bc_batch):
        events.append("distill")
        assert not targets.requires_grad and targets.shape == (4, 2)
        assert int((states >= 10).sum()) == (0 if len(snapshots) == 1 else 2)
        s, a, m = bc_batch(torch.arange(4))
        idx = s[:, 0].long()
        torch.testing.assert_close(a, demos[idx])
        torch.testing.assert_close(m, mask[idx])
        return distill(model, states, targets, policy, rng, bc_batch)

    def collect(act, n):
        events.append("collect")
        data = transitions(10, n)
        a = act(data.obs)
        assert a.shape == (n, 1) and a.abs().max() <= 0.2 and not a.requires_grad
        return data._replace(action=a)

    monkeypatch.setattr(online, "_calibrate", check_calibration)
    monkeypatch.setattr(online, "_distill", check_distillation)
    history = offline_to_online(
        actor,
        critic,
        offline,
        collect,
        calibration_obs=held_out,
        config=cfg,
        reference=bc,
        chunk_dim=2,
        demos=demos,
        demo_mask=mask,
    )
    assert events == ["calibrate", "distill"] + ["collect", "calibrate", "distill"] * 2
    assert [row.transitions for row in history] == [0, 3, 6]
    assert all(row.td_loss >= 0 for row in history)
    assert not torch.equal(actor.net[0].weight, initial["net.0.weight"])
    assert not torch.equal(critic.q1[0].weight, initial_q["q1.0.weight"])
    assert not torch.equal(snapshots[0][0].q1[0].weight, snapshots[-1][0].q1[0].weight)
    for snap, saved in snapshots:
        torch.testing.assert_close(snap.state_dict(), saved, rtol=0, atol=0)
    torch.testing.assert_close(bc.state_dict(), initial, rtol=0, atol=0)


def test_no_bc_or_critic_warmup_is_reproducible():
    torch.manual_seed(13)
    actor = FlowActor(1, 1, hidden_dims=(8,))
    critic = TwinQ(1, 1, hidden_dims=(8,))
    cfg = OnlineConfig(
        policy=RetraQConfig(outer_iterations=1, lam_bc=0, n_bank=6, n_fm=2, batch_size=4, steps=3),
        offline_critic_steps=0,
        blocks=1,
        collect_steps=4,
        critic_steps=2,
        critic_batch_size=6,
        capacity=3,
    )

    def run():
        model, q = deepcopy(actor), deepcopy(critic)

        def collect(act, n):
            batch = transitions(2, n)
            return batch._replace(action=act(batch.obs))

        logs = offline_to_online(
            model, q, transitions(0, 8), collect, calibration_obs=torch.ones(4, 1), config=cfg
        )
        assert logs[0].td_loss is None
        return model.state_dict(), q.state_dict(), logs

    first = run()
    torch.randn(100)
    second = run()
    assert first[2] == second[2]
    torch.testing.assert_close(first[:2], second[:2], rtol=0, atol=0)


def test_partial_execution_requires_full_bc_labels_before_updates():
    actor = FlowActor(1, 2, hidden_dims=(8,))
    critic = TwinQ(1, 1, hidden_dims=(8,))
    cfg = OnlineConfig(policy=RetraQConfig(lam_bc=1), capacity=8)
    with pytest.raises(ValueError, match="full demonstrations"):
        offline_to_online(
            actor,
            critic,
            transitions(0, 4),
            None,
            calibration_obs=torch.ones(2, 1),
            config=cfg,
            chunk_dim=2,
        )
    assert all(p.grad is None for p in critic.parameters())
