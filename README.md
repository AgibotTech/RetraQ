# RetraQ: Manifold-Constrained Critic Guidance for Flow Policies in RL

<p align="center">
  <a href="https://retraq.github.io/"><img src="https://img.shields.io/badge/Project-Page-007ec6?style=plastic" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.32148"><img src="https://img.shields.io/badge/arXiv-2611.32148-b31b1b?style=plastic" alt="arXiv 2611.32148"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick-Start-6a9a12?style=plastic" alt="Quick start"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-8064a2?style=plastic" alt="Citation"></a>
</p>

![RetraQ overview](teaser.png)

**RetraQ** (Retraction-based Q-guidance) refines actions from a pretrained flow policy while keeping them close to the demonstrations. A critic may predict high values for actions outside the region covered by the data. RetraQ first filters the critic gradient through the Jacobian of the frozen flow's denoising map. It then applies the map itself to bring the updated action back toward the behavior manifold.

This PyTorch implementation provides three entry points.

- [`build_target()`](src/retraq/target.py) refines a batch of sampled actions in one RetraQ step.
- [`improve()`](src/retraq/trainer.py) distills refined actions into a flow policy offline. After distillation, the actor can run without the critic.
- [`offline_to_online()`](src/retraq/online.py) fits a critic offline, distills the policy, and alternates data collection with critic and actor updates.

Both examples run on CPU. For experiments, supply your own dataset, policy weights, and environment.

## Quick start

Use Python 3.10+ and PyTorch 2.0+. From the repository root, install the package with its test dependencies and run the examples.

```bash
python -m pip install -e '.[test]'
python examples/minimal_train.py
python examples/minimal_online.py
python -m pytest -q
```

- [Offline distillation](examples/minimal_train.py) runs two rounds on synthetic data and prints the calibrated step size, median displacement, and a sampled action.
- [Offline-to-online training](examples/minimal_online.py) learns to control a scalar state. It fits a behavior policy, trains on offline transitions, then collects 32 new transitions in each of two online blocks. It reports the TD loss and step size at 0, 32, and 64 online transitions.

## The RetraQ update

For a fixed observation $s$, let $a$ be an action chunk sampled from the current policy and $a_{\mathrm{exec}}$ its executed prefix. At guidance time $t_g$, the frozen behavior-cloned (BC) policy defines a denoising map $R$. The update in [Section 4 of the paper](https://arxiv.org/html/2611.32148v2#S4) is

$$
\begin{aligned}
R(a) &= t_g a + (1-t_g)\,v_{\mathrm{BC}}(t_g a, t_g, s), \\
g &= \nabla_a Q(s, a_{\mathrm{exec}}), \\
\tilde{g} &= J_R(a)\,g, \\
a^+ &= R(a + \eta\,\tilde{g}).
\end{aligned}
$$

[`project_vector()`](src/retraq/target.py) computes the Jacobian–vector product with `torch.func.jvp` without materializing the Jacobian. When the critic scores only the executed prefix, the remaining entries of $g$ are zero. The filter and retraction still act on the full chunk.

[`calibrate_eta()`](src/retraq/calibration.py) selects $\eta$ so that the median of $\lVert a^+ - R(a)\rVert_2$ matches `d_target`. Measuring from $R(a)$ isolates the displacement caused by the critic. `improve()` calibrates once per call. `offline_to_online()` recalibrates before each actor update block. If the requested displacement falls outside the search range, training continues with a boundary step size and the returned calibration reports `converged=False`.

## Offline distillation

Start with a pretrained BC actor, a critic differentiable with respect to its action input, and paired observations and demonstrations. The [reference models](src/retraq/models.py) are `FlowActor` and `ChunkCritic`. Custom PyTorch modules can use the same interface.

| Input | Shape and meaning |
| --- | --- |
| `obs` | `[N, O]` observations or precomputed features |
| `demos` | `[N, D]` demonstrated action chunks, flattened in time order |
| `mask` | Optional `[N, D]` mask with 1 for valid coordinates and 0 for padding |
| `actor(x, t, obs)` | Maps `[B, D]`, `[B]`, and `[B, O]` to velocities of shape `[B, D]` |
| `critic(obs, prefix)` | Maps `[B, O]` and `[B, exec_dim]` to one Q-value per sample, shaped `[B]` or `[B, 1]` |

Keep the models and tensors on the same device and use consistent floating-point precision and action coordinates. Flow time runs from noise at 0 to data at 1.

For example, a policy that predicts 16 steps with 7 action dimensions per step has `D = 112`. If the controller executes the first 8 steps, the critic receives `exec_dim = 56`. Set `exec_dim = D` when executing the entire chunk.

```python
import torch
from retraq import RetraQConfig, improve, sample

cfg = RetraQConfig(t_g=0.9, d_target=0.05)
cal = improve(actor, critic, obs, demos, exec_dim=8 * 7, config=cfg)
print(cal.eta, cal.achieved, cal.converged)

# Sample the first eight actions from the distilled policy.
noise = torch.randn_like(demos[:1])
chunk = sample(actor.eval(), obs[:1], noise, steps=cfg.steps)
prefix = chunk.reshape(1, 16, 7)[:, :8]
```

`improve()` **updates the actor in place** and freezes copies of the critic and the initial actor. To reuse the same BC reference across calls, keep a separate copy of the original policy and pass `reference=original_bc`. For padded demonstrations, pass `mask=mask`.

Each round samples fresh actions, refines them, and holds the detached targets fixed for `n_fm` Adam steps. The [flow matching loss](src/retraq/flow.py) sums the squared error over action coordinates for each refined target. The BC term averages the error over valid demonstration coordinates. See [`RetraQConfig`](src/retraq/trainer.py) for all defaults.

<details>
<summary>Load reference models from checkpoint dictionaries</summary>

For checkpoints containing the model configuration and state dictionary, restore the networks before calling `improve()`.

```python
from retraq.models import ChunkCritic, FlowActor

actor = FlowActor(**actor_ckpt["model_cfg"])
actor.load_state_dict(actor_ckpt["model_state"])
critic = ChunkCritic(**critic_ckpt["model_cfg"])
critic.load_state_dict(critic_ckpt["model_state"])
```

</details>

## Offline-to-online training

Start with a behavior-cloned actor and an offline dataset of transitions. Use [`TwinQ`](src/retraq/models.py) for tasks with general real-valued returns. Reserve a batch of observations for calibration and keep it separate from training data. The short run below assumes full action execution and a user-supplied `collect` function. Its budgets are illustrative.

```python
from retraq import OnlineConfig, RetraQConfig, Transitions, offline_to_online
from retraq.models import TwinQ

offline = Transitions(obs, action, reward, next_obs, mask)
critic = TwinQ(obs.shape[1], action.shape[1], hidden_dims=(64, 64)).to(obs)
cfg = OnlineConfig(
    policy=RetraQConfig(outer_iterations=1, n_fm=20, steps=8, n_bank=128, lam_bc=0),
    offline_critic_steps=100,
    blocks=3,
    collect_steps=64,
    critic_steps=64,
)
history = offline_to_online(
    actor,
    critic,
    offline,
    collect,
    calibration_obs=held_out_obs,
    config=cfg,
)
for row in history:
    print(row.block, row.transitions, row.td_loss, row.calibration.eta)
```

The function updates both models in place. Block 0 fits the critic on offline data and performs `policy.outer_iterations` rounds of distillation. Set `offline_critic_steps=0` to start with an already trained critic. Each subsequent block runs the following steps.

1. **Collect.** Your `collect(act, n)` callback runs the current policy for `n` decisions and returns a `Transitions` batch. Call `act(obs_batch)` with shape `[B, O]` to get actions of shape `[B, E]`. See the [working collector](examples/minimal_online.py).
2. **Update the critic.** [Mixed replay](src/retraq/replay.py) draws a random minibatch from the offline dataset and the online ring buffer, split equally by default. The [TD update](src/retraq/critic.py) fits both heads to $r + \gamma m \, \bar Q(s', a')$, where the current actor samples $a'$ and $\bar Q$ averages the two target heads. The target network tracks the critic by Polyak averaging.
3. **Update the actor.** Freeze a snapshot of the refreshed critic. Recalibrate $\eta$ on the same held-out observations with fresh actions. Build targets on a mix of recent online observations and random offline observations, then distill them. The BC reference stays frozen throughout training.

### Transition format

| Field | Shape | Meaning |
| --- | --- | --- |
| `obs`, `next_obs` | `[N, O]` | State before and after the executed action |
| `action` | `[N, E]` | Action actually executed, in the critic's coordinates |
| `reward` | `[N]` | Reward accumulated over the decision |
| `mask` | `[N]` | Bootstrap weight, 0 when no future value is due and 1 when bootstrapping |

Use the same format for offline and collected data. For time limits, keep bootstrapping when the underlying task continues and store the final observation before reset. `action_limit` defaults to 1 for normalized actions. Set it to `None` to disable clipping during collection and TD bootstrapping. RetraQ refinement always uses raw model outputs.

For action chunks, one transition spans the executed prefix. Set `chunk_dim=D` if the actor predicts more coordinates than it executes. Use the discounted reward over the chunk and set `gamma` to the per-decision discount. For a fixed horizon of $H$ steps this is $\gamma_{\rm step}^H$.

[`OnlineConfig`](src/retraq/online.py) controls the training budgets and the two mixing ratios, `online_fraction` for TD minibatches and `recent_fraction` for actor targets. The online configuration defaults to `lam_bc=0`. To enable a BC loss, set `policy.lam_bc` through `RetraQConfig` and supply full demonstrations aligned with `offline.obs` via `demos`. If omitted, the offline actions must be full demonstrations. The optional `demo_mask` marks valid coordinates and is independent of the TD mask.

## Citation

If you use RetraQ in your research, please cite our paper.

```bibtex
@misc{liu2026retraq,
  title         = {{RetraQ}: Manifold-Constrained Critic Guidance for Flow Policies in {RL}},
  author        = {Xuanzhuo Liu and Wu Chen and Ruixiang Wu and Shuai Yuan and
                   Chuankang Li and Tongxin Li and Maoqing Yao and Guanghui Ren},
  year          = {2026},
  eprint        = {2611.32148},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.32148}
}
```

## License

See the [Apache License 2.0](LICENSE-APACHE-2.0) and the copyright notices in the source files.
