# TD-MPC2

TD-MPC2 is the second world-model family in jepa-agent, a port of the
architecture, training objective and planner of Hansen et al., "TD-MPC2:
Scalable, Robust World Models for Continuous Control" (ICLR 2024). It trains
offline and goal-conditioned on the same trajectory datasets as the JEPA world
models and is evaluated under the same goal protocol. Unlike the JEPA latent,
which self-supervised prediction alone shapes, the TD-MPC2 latent is also
shaped by reward and value gradients.

As with the [JEPA models](../../docs/design/world-model.md), you select each
component by config, and a new variant is one component plus one YAML file.

## Entry points

| script | purpose |
|---|---|
| `projects/tdmpc2/train.py` | train a model; pick the data with `env=<name> dataset=<name>` |
| `projects/tdmpc2/plan.py` | evaluate a checkpoint with MPPI (`planner=mppi`, `agent=planner`) |
| `projects/tdmpc2/train_decoder.py` | fit a [decoder probe](#decoder-probe) on a trained checkpoint |

```bash
python projects/tdmpc2/train.py                   # PushT, conv512 trunk
python projects/tdmpc2/plan.py ckpt_path=<run>/checkpoints/model_latest.pt
```

TD-MPC2 checkpoints use the JEPA checkpoint format, so `load_model` and the
shared evaluation code work on both families, under the same
[goal protocol](../../docs/design/agents.md).

## Model

The model encodes each frame to a latent and predicts the next latent from the
current one and an action. Three heads read the latent. A reward head and an
ensemble of Q functions score a transition toward a goal, and a policy prior
proposes actions.

```text
obs {visual} ──► encoder (trunk -> SimNorm latent) ──► z          [swappable trunk]
z, a ──► predictor (MLPPredictor) ──► z'                          [swappable]
z, a, z_g ──► reward head ──► r̂        (symlog two-hot bins)
z, a, z_g ──► Q ensemble  ──► Q̂        (symlog two-hot bins; EMA targets)
z,    z_g ──► policy prior ──► π(a)    (squashed Gaussian, ±action_bound)
```

The latent is simplicial-normalized (SimNorm), a softmax over groups of units,
and the heads are LayerNorm and Mish MLPs. Reward and Q are learned as
classification over symlog-spaced bins, as in the original. The reward, Q and
policy heads take a goal latent `z_g` from the same encoder, while the dynamics
are goal-free. One latent step is one frameskip action.

The model works in the original's [-1, 1] action range. It divides the
dataset's normalized actions by `model.action_scale` (3), and the policy and
planner bound actions to `model.action_bound` (1). TD-MPC2 reads pixels only
and ignores the datasets' proprioception.

### Encoder trunks

The encoder runs each frame through a visual trunk, then maps the trunk's
features to one SimNorm latent. Select the trunk with
`tdmpc2/encoder@model.encoder=<name>`.

| trunk | description |
|---|---|
| `conv512` (default) | The original's pixel path at 224 px. Five stride-2 convolutions flatten a frame to exactly 512 features, and SimNorm applies to them directly. |
| `conv` | The original's four-conv stack at 224 px (18432 features), projected to the latent by two normalized linear layers. Offline, this projection can collapse to a constant latent. |
| `dino` | The JEPA arms' `dino_channel` stack, a frozen DINOv2-S/14 with a trainable channel projector on the 196 px grid, so both families see the same visual features. |

The conv trunks apply random-shift augmentation at all times, in training and
when acting, as the original does. The `dino` trunk has none, because a pixel
shift under a frozen backbone changes the tokens nonlinearly.

```bash
python projects/tdmpc2/train.py tdmpc2/encoder@model.encoder=dino # frozen DINO
```

To add a trunk, write `configs/tdmpc2/encoder/<name>.yaml` that wraps your
encoder in `TDMPC2Encoder`, with `image_size: ${model.image_size}` on the trunk
node. Nothing else changes, because training, planning and checkpointing see
only the latent.

### Predictor

The dynamics is the shared MLP predictor (`mlp`), which predicts one step from
one frame and ends in SimNorm, like the original's LayerNorm and Mish MLP. It
takes actions in the dataset's normalized units, so the GD and CEM planners can
also drive it. To add a predictor, write `configs/tdmpc2/predictor/<name>.yaml`
and select it with `tdmpc2/predictor@model.predictor=<name>`. The trainer feeds
one frame per step, so it does not support a history-conditioned predictor.

## Training

Each training sample is a window of H+1 frames at the frameskip stride, with
H actions. It gets a goal from its own future, up to `goal_future_env_steps`
past the window, and per-step rewards are computed against that goal.

- `reward: sparse` uses the env's own success criterion, the same one
  evaluation uses.
- `reward: shaped` uses the negative z-scored state distance.

The update is the TD-MPC2 objective, weighted over time by `rho^t`. It combines
latent consistency between predicted and encoded next latents, with the targets
detached, and soft cross-entropy losses for the reward and the TD value. The
target ensemble stays in eval mode, so TD targets never see Q dropout. A
separate policy step maximizes scale-normalized Q with an entropy bonus.

```text
# sketch of TDMPC2Trainer._losses and update in jepa_agent/training/train_tdmpc2.py
z, z_goal = encode(obs[0]), encode(goal_obs)
next_z = encode(obs[1:]).detach()                    # consistency targets
for t in range(H):                                   # H = training.horizon
    td = r[t] + discount * min(two EMA target Qs at (next_z[t], pi(next_z[t], z_goal)))
    value_loss += rho**t * soft_ce(every Q head at (z, a[t], z_goal), td)
    reward_loss += rho**t * soft_ce(reward head at (z, a[t], z_goal), r[t])
    z = next(z, a[t])
    consistency += rho**t * mse(z, next_z[t])
loss = (consistency_coef * consistency + reward_coef * reward_loss + value_coef * value_loss) / H
model step on loss
# the policy step, on the detached rollout z_0..z_H with the Q heads frozen
q_t = mean of two Qs at (z_t, pi(z_t, z_goal), z_goal)
policy step on -mean over t of rho**t * (q_t / q_scale + entropy_coef * entropy_t)
soft_update_target()                                 # EMA of the Q ensemble at rate tau
```

The discount follows the original's episode-length heuristic
(`training.discount: auto`). It is 0.95 for the 100-step evaluation budget, and
the checkpoint records it. Windows never cross episode ends. There are no
terminal flags, so TD targets always bootstrap.

## Planning

The planner is MPPI (`planner=mppi`). It samples action sequences around a
running mean, adds `num_pi_trajs` rollouts from the policy prior, and scores
each by its discounted predicted rewards plus a terminal Q.

```text
# sketch of MPPIPlanner.plan in jepa_agent/planning/planners/mppi.py
z0, zg = encode(current frame), encode(goal frame)
mean, std = the previous plan's unexecuted tail (else zeros), max_std
pi_seqs = num_pi_trajs action sequences rolled out from z0 under pi(z, zg)
for i in range(iterations):
    samples = concat(clamp(mean + std * noise), pi_seqs)     # num_samples sequences in all
    value = sum over t of discount**t * reward(z_t, a_t, zg)
            + discount**H * mean of two Qs at (z_H, pi(z_H, zg), zg)
    elites = the num_elites samples with the highest value
    w = softmax(temperature * (elite values - their max))
    mean = sum(w * elites)
    std = sqrt(sum(w * (elites - mean)**2)).clamp(min_std, max_std)
return mean                                                   # also warm-starts the next replan
```

It discounts with the checkpoint's training discount unless you set
`planner.discount`. Unlike GD and CEM, it needs no goal-image objective, because
the reward and value heads carry the goal.

## Decoder probe

TD-MPC2 trains no decoder. To see what the model imagines, `train_decoder.py`
fits a single-token pixel decoder (`transposed_conv`) on a trained checkpoint's
detached latents, from shifted frames as the planner sees them. The probe cannot
change the representation, so its checkpoint plans exactly like the one it was
fitted on. With `decode_for_viz=true`, `plan.py` adds the decoder pane to the
rollout videos.

```bash
python projects/tdmpc2/train_decoder.py ckpt_path=<run>/checkpoints/model_latest.pt \
    env=<name> dataset=<name>
python projects/tdmpc2/plan.py ckpt_path=<probe_run>/checkpoints/model_latest.pt decode_for_viz=true
```

`objective.losses.pred_recon_mse.weight=<w> training.horizon=<H>` also fits the
head on the model's own H-step rollouts. It is off by default, because a
decoder trained on predictions hides prediction error.

## Results

The results compare the defaults with the first TD-MPC2 port (merge commit
a620d500a). The defaults differ from it in the `[-1, 1]` action range, the
discount heuristic and the `conv512` encoder. They also keep the target
ensemble in eval mode, called the target-ensemble fix below.

### OGBench point mazes

On the five OGBench point mazes (maze, arena, bottleneck, circle, spiral) at
frameskip 1, the defaults reach 0.95 success at the final checkpoint, against
0.59 for the original port with the target-ensemble fix. The defaults were
chosen on these mazes.

- **Training.** 50 epochs at batch 256, a checkpoint every 10 epochs, sparse
  reward and training seeds 0 and 1. Each model trains on a collection's expert,
  holdout, mixed and zeros regimes, and validates on its held-out `val-*`
  regimes.
- **Evaluation.** MPPI at its defaults with evaluation seed 100. Goals are the
  final states of the 20 held-out expert episodes, sampled to 60 episodes
  (`task_source=dset_final`). Each episode allows 20 replans of 5 env steps.
  Success is the maze criterion at any env step of an executed block
  (`success_check=every_env_step`).

Each number is a mean over the 10 (maze, seed) cells. Every row includes the
target-ensemble fix, and its overrides reproduce it from the defaults.

| configuration | overrides | final | epochs 30-50 | epoch 10 |
|---|---|---|---|---|
| Original port with the target-ensemble fix (γ 0.99, actions in ±3, `conv`) | `model.action_bound=3.0 model.action_scale=1.0 training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.59 | 0.65 | 0.25 |
| discount heuristic alone | `model.action_bound=3.0 model.action_scale=1.0 tdmpc2/encoder@model.encoder=conv` | 0.75 | 0.70 | 0.20 |
| `[-1, 1]` action range alone | `training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.84 | 0.67 | 0.20 |
| both | `tdmpc2/encoder@model.encoder=conv` | 0.88 | 0.83 | 0.34 |
| **both + `conv512` (the defaults)** | none | **0.95** | **0.94** | **0.73** |

At the original's planning cadence (`planner.horizon_env_steps=3
agent.n_taken_env_steps=1 max_replans=100`), the final checkpoints give 0.52 /
0.75 / 0.70 / 0.87 / 0.93 for the same rows. A 3-frame stack on the last row
scores 0.83, because without a normalization before SimNorm the stacked input
saturates it.

The default success check, `block_end`, judges only the state each block ends
in. Under either check, the maze seed-0 final checkpoint of the last row scores
0.75, as recorded.

This command trains and evaluates one (maze, seed) cell.

```bash
python projects/tdmpc2/train.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> frameskip=1 training.seed=<0|1> training.epochs=50 \
    training.save_every_x_epoch=10 <row overrides>
python projects/tdmpc2/plan.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> 'dataset.val_splits=[val-expert]' \
    ckpt_path=<run>/checkpoints/model_latest.pt task_source=dset_final n_evals=60 seed=100 \
    max_replans=20 success_check=every_env_step
```

### PushT

On PushT the defaults learn faster than the original port, but every row caps
at 0.3 to 0.45 success. PushT is the config's default task, on the DINO-WM
`pusht_noise` dataset.

- **Training.** Frameskip 5, 5 epochs at batch 256, sparse reward and training
  seeds 0 and 1.
- **Evaluation.** `plan.py` at its PushT defaults: 50 goals taken 25 env steps
  ahead in validation trajectories, 20 replans of 5 env steps and evaluation
  seed 100. Success counts at any env step (`success_check=every_env_step`) and
  was not re-measured under `block_end`.

The table gives each epoch checkpoint's success, averaged over the two seeds.

| configuration | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 |
|---|---|---|---|---|---|
| Original port as merged (commit a620d500a, no target-ensemble fix) | 0.00 | 0.03 | 0.20 | 0.28 | 0.25 |
| Original port's configuration with the target-ensemble fix | 0.05 | 0.11 | 0.13 | 0.21 | 0.29 |
| **the defaults** | **0.27** | **0.36** | **0.40** | **0.36** | **0.32** |

The defaults are also stable across seeds. They reach 0.30 or more from epoch 2
in both seeds, while each original-port row has one seed near zero through
epoch 2 or 3. The target-ensemble fix alone changes nothing measurable. With 50
goals, a cell is noisy to about ±0.07.

A dense reward does not lift the cap. With `training.reward=shaped` on the
defaults, each checkpoint scores 0.32 to 0.44, while the agent ends much closer
to the goal on its failures. The ceiling is therefore the precision of the block
pose in the latent, not the sparse objective.

The defaults row needs only `dataset.data_path=<pusht_noise>` and
`training.seed=<seed>`, plus `success_check=every_env_step` at evaluation. The
second row adds `tdmpc2/encoder@model.encoder=conv model.action_bound=3.0
model.action_scale=1.0 training.discount=0.99`. The "as merged" row runs commit
a620d500a unchanged.

## Reference parity

The parity suite in `tests/parity` checks the port numerically against
[nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) at `e9f5932`.
It covers the layers and their init, the encoders, the policy and value heads,
the MPPI update, one full training step and the shared hyperparameters. The
tests copy reference weights into the port and replace torch's samplers with
deterministic stand-ins.

The suite runs only when `TDMPC2_REF` is set, from an interpreter with the
reference's pinned versions.

```bash
uv venv /tmp/refenv --python 3.12
uv pip install --python /tmp/refenv/bin/python "torch==2.7.1" "torchvision==0.22.1" \
    "tensordict==0.8.3" numpy omegaconf hydra-core einops pytest tqdm
git clone https://github.com/nicklashansen/tdmpc2 /tmp/tdmpc2-ref && git -C /tmp/tdmpc2-ref checkout e9f5932
TDMPC2_REF=/tmp/tdmpc2-ref/tdmpc2 /tmp/refenv/bin/python -m pytest tests/parity -q -p no:cacheprovider
```
