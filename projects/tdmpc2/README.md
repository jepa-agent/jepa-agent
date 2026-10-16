# TD-MPC2

TD-MPC2 is the second world-model family in jepa-agent. It ports the architecture,
training objective and planner of Hansen et al., "TD-MPC2: Scalable, Robust World
Models for Continuous Control" (ICLR 2024). Here it is trained offline and
goal-conditioned, on the same trajectory datasets as the JEPA world models, and
evaluated under the same goal protocol. The JEPA latent is shaped by self-supervised
prediction alone. The TD-MPC2 latent is also shaped by reward and value gradients.

As with the JEPA models in [docs/design/world-model.md](../../docs/design/world-model.md),
each technique is a component that you select by config. Adding a variant means
implementing one component and adding one YAML file.

## Model

The model encodes each frame to a latent and predicts the next latent from the current
one and an action. Three heads read the latent. A reward head and an ensemble of Q
functions score a transition toward a goal, and a policy prior proposes actions.

```
obs {visual} ──► encoder (trunk -> SimNorm latent) ──► z          [swappable trunk]
z, a ──► predictor (MLPPredictor) ──► z'                          [swappable]
z, a, z_g ──► reward head ──► r̂        (symlog two-hot bins)
z, a, z_g ──► Q ensemble  ──► Q̂        (symlog two-hot bins; EMA targets)
z,    z_g ──► policy prior ──► π(a)    (squashed Gaussian, ±action_bound)
```

The latent is simplicial-normalized (SimNorm), a softmax over groups of units. The heads
are LayerNorm and Mish MLPs. Reward and Q are learned as classification over
symlog-spaced bins, as in the original. The reward, Q and policy heads take a goal
latent `z_g` from the same encoder, while the dynamics are goal-free. One latent step
is one frameskip action.

The model works in the original's [-1, 1] action range. The dataset's normalized actions
are divided by `action_scale` (3) on the way in and multiplied back on the way out. The
policy and the planner bound actions to `action_bound` (1). TD-MPC2 sees pixels only,
because the datasets it trains on carry no proprioception.

### Encoder trunks

The encoder runs each frame through a visual trunk, then maps the trunk's features to
one SimNorm latent per frame. The trunk is the part you swap, and any visual encoder
works.

- `conv512` is the default. It is the original's pixel path at 224 px. Five stride-2
  convolutions flatten a frame to exactly 512 features, and SimNorm applies to them
  directly, with no projection and no LayerNorm. Random-shift augmentation is always on.
  Offline, a normalized projection between the conv features and SimNorm can collapse
  to a constant latent, and this design has no such projection.
- `conv` is the original's four-conv stack at 224 px (18432 features). Two normalized
  linear layers project it to the latent.
- `dino` is the JEPA arms' `dino_channel` stack, a frozen DINOv2-S/14 with a trainable
  channel projector on the 196 px grid, so both families see identical visual features.
  It has no shift augmentation, because a pixel shift under a frozen backbone changes
  the tokens nonlinearly.

```bash
python projects/tdmpc2/train.py                                   # conv512
python projects/tdmpc2/train.py tdmpc2/encoder@model.encoder=dino # frozen DINO
```

To add a trunk, add `configs/tdmpc2/encoder/<name>.yaml` with `TDMPC2Encoder` over your
encoder, and give the trunk node `image_size: ${model.image_size}`. Select it with
`tdmpc2/encoder@model.encoder=<name>`. Training, planning and checkpointing see only the
latent, so nothing else changes.

### Predictor

The latent dynamics is the shared MLP predictor (`mlp`, the default). It predicts one
step from one frame and ends in SimNorm, which matches the original's LayerNorm and Mish
MLP. Actions enter it in the dataset's normalized units, so the shared GD and CEM
planners can also drive these dynamics unchanged.

To add a predictor, add `configs/tdmpc2/predictor/<name>.yaml` and select it with
`tdmpc2/predictor@model.predictor=<name>`. A history-conditioned predictor raises
`num_hist`, but the trainer assumes one step from one frame.

## Training

Training is offline, from the shared trajectory datasets. Each sample is a window of H+1
frames at the frameskip stride, with H actions. It is relabelled with a goal from its
own future, up to `goal_future_env_steps` past the window. Per-step rewards are computed
against that goal.

- `reward: sparse` uses the env's own success criterion, the same one evaluation uses.
- `reward: shaped` uses the negative z-scored state distance.

The update is the TD-MPC2 objective, weighted over time by `rho^t`. It combines latent
consistency between predicted and encoded next latents, with the targets detached, and
soft cross-entropy losses for the reward and the TD value. The value targets bootstrap
through the EMA target ensemble, as `r + γ · min of two target Qs at π(z')`. A separate
policy step maximizes scale-normalized Q with an entropy bonus.

The discount γ follows the original's episode-length heuristic (`training.discount:
auto`). It is 0.95 for the 100-step evaluation budget, and the checkpoint records it.
Windows never cross episode ends. There are no terminal flags, so TD targets always
bootstrap.

## Planning

The planner is MPPI (`planner=mppi`). It samples action sequences from a Gaussian around
a running mean and adds `num_pi_trajs` rollouts from the policy prior. It scores each
sequence by its imagined return, the discounted predicted rewards plus a terminal Q
under the prior. Over `iterations` it refits the mean and standard deviation to the
softmax-weighted elites. It returns the elite-weighted mean sequence and warm-starts
the next replan from it.

MPPI discounts with the checkpoint's training discount by default (`planner.discount:
null`), and a number overrides it. Unlike GD and CEM, it needs no goal-image objective,
because the reward and value heads carry the goal.

## Results

### OGBench point mazes

On the five OGBench point mazes, the defaults reach 0.95 success at the final
checkpoint, against 0.59 for the original port's configuration with the target-ensemble fix.
They were chosen on
the five OGBench point mazes (maze, arena,
bottleneck, circle, spiral) at frameskip 1. Those defaults are the `[-1, 1]` action
range, the discount heuristic, the `conv512` encoder and the target ensemble in eval
mode. Each model trains for 50 epochs at batch 256, with checkpoints every 10 epochs,
sparse reward and training seeds 0 and 1. It trains on a collection's expert, holdout,
mixed and zeros regimes, and is validated on its held-out `val-*` regimes.

Evaluation uses MPPI with the `planner=mppi` settings and evaluation seed 100. Goals
are the final states of the 20 held-out expert episodes, sampled to 60 episodes
(`task_source=dset_final`). Each episode allows 20 replans of 5 env steps, and success
is the maze criterion. Each number is a mean over the 10 (maze, seed) cells. The columns
give the final checkpoint, the mean over the epoch-30/40/50 checkpoints, and the epoch-10
checkpoint.

The first row is the configuration of the first TD-MPC2 port (merge commit a620d500a). Every row
includes the target-ensemble fix, and the overrides reproduce each row on the current
defaults.

| configuration | overrides | final | epochs 30-50 | epoch 10 |
|---|---|---|---|---|
| Original port with the target-ensemble fix (γ 0.99, actions in ±3, `conv`) | `model.action_bound=3.0 model.action_scale=1.0 training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.59 | 0.65 | 0.25 |
| discount heuristic alone | `model.action_bound=3.0 model.action_scale=1.0 tdmpc2/encoder@model.encoder=conv` | 0.75 | 0.70 | 0.20 |
| `[-1, 1]` action range alone | `training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.84 | 0.67 | 0.20 |
| both | `tdmpc2/encoder@model.encoder=conv` | 0.88 | 0.83 | 0.34 |
| **both + `conv512` (the defaults)** | none | **0.95** | **0.94** | **0.73** |

At the original's planning cadence (`planner.horizon_env_steps=3
agent.n_taken_env_steps=1 max_replans=100`), the final checkpoints give 0.52 / 0.75 /
0.70 / 0.87 / 0.93 for the same rows. A 3-frame stack on the last row scored 0.83 and
was not adopted. Without a normalization before SimNorm, the stacked input saturates it.

These evaluations count success at any env step of an executed block
(`success_check=every_env_step`). The current default is `block_end`, which judges the
state each block ends in. Under either check, the maze seed-0 final checkpoint of the
last row scores 0.75 on the current code, as recorded.

This command trains and evaluates one (maze, seed) cell.

```bash
python projects/tdmpc2/train.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> frameskip=1 training.seed=<0|1> training.epochs=50 \
    training.save_every_x_epoch=10 <row overrides>
python projects/tdmpc2/plan.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> 'dataset.val_splits=[val-expert]' \
    ckpt_path=<run>/checkpoints/model_latest.pt task_source=dset_final n_evals=60 seed=100 max_replans=20
```

### PushT

On PushT the defaults learn faster than the original port's configuration, but every row caps
at 0.3 to 0.45 success. The same defaults run on the config's
default task, the DINO-WM `pusht_noise` dataset.
Training uses frameskip 5, 5 epochs at batch 256, sparse reward and training seeds 0
and 1. Evaluation uses `plan.py` at its PushT defaults. These are 50 goals taken 25 env
steps ahead in validation trajectories, 20 replans of 5 env steps and evaluation seed
100. Success counts at any env step (`success_check=every_env_step`) and was not
re-measured under `block_end`. The table gives the success of each epoch checkpoint,
as the mean over the two seeds.

| configuration | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 |
|---|---|---|---|---|---|
| Original port as merged (commit a620d500a, no target-ensemble fix) | 0.00 | 0.03 | 0.20 | 0.28 | 0.25 |
| Original port's configuration with the target-ensemble fix | 0.05 | 0.11 | 0.13 | 0.21 | 0.29 |
| **the defaults** | **0.27** | **0.36** | **0.40** | **0.36** | **0.32** |

The defaults learn faster and are stable across seeds. They reach 0.30 or more from
epoch 2 in both seeds, while each original-port row has one seed near zero through epoch 2 or 3.
The target-ensemble fix alone changes nothing measurable. With 50 goals, a cell is
noisy to about ±0.07.

Every row caps at 0.3 to 0.45, and a dense reward does not lift that. With
`training.reward=shaped` on the defaults, each checkpoint scores 0.32 to 0.44, while the
agent ends much closer to the goal on its failures. The ceiling is therefore the
precision of the block pose in the latent, not the sparse objective.

The original-port rows use `tdmpc2/encoder@model.encoder=conv model.action_bound=3.0
model.action_scale=1.0 training.discount=0.99` on the current code. The "as merged" row runs commit a620d500a unchanged.
PushT needs no overrides beyond `dataset.data_path=<pusht_noise>` and
`training.seed=<seed>`.

## Decoder probe

TD-MPC2 trains no decoder. To see what the model imagines, the shared decoder probe
fits a single-token pixel decoder head on a trained checkpoint afterwards. The project
default head is `model/head@decoder=transposed_conv`. The encoder latents are detached,
so the probe cannot change the representation or the planner, and a decoder checkpoint
plans exactly like the checkpoint it was fitted on. Random-shift augmentation stays on,
as in the original, so the probe sees latents from shifted frames, just as the planner
does.

The probe writes a TD-MPC2 checkpoint with the decoder attached. `plan.py ...
decode_for_viz=true` then renders the decoder pane of the rollout videos.

```bash
python projects/tdmpc2/train_decoder.py ckpt_path=/path/model_100.pt env=<name> dataset=<name>
python projects/tdmpc2/plan.py ckpt_path=<run>/checkpoints/model_latest.pt decode_for_viz=true
```

`objective.losses.pred_recon_mse.weight=<w> training.horizon=<H>` also fits the head on
the model's own H-step rollouts. It is off by default, because a decoder trained on
predictions hides prediction error. Decoded frames are in the `[-1, 1]` range and
unclamped, like the JEPA decoder heads, and the video writer clips them when it renders.

## Checkpoints and evaluation

TD-MPC2 checkpoints use the same checkpoint format as the JEPA models, marked
`kind="tdmpc2"`. `load_model(path)` rebuilds any kind, so evaluation code works for both
families. The episode loop, reports, metrics and representation probes treat TD-MPC2
like any world model, under the shared goal protocol of
[docs/design/agents.md](../../docs/design/agents.md).

## Reference parity

`tests/parity/test_parity.py` checks the port numerically against
[nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) at `e9f5932`. It covers
the discrete-regression math, the MLP blocks and their init, the shift augmentation and
the conv stack at 64 px, and the encoder tails. It also covers the policy prior, the
value heads and return estimate, the MPPI fitted mean, the running scale, one full
training step, the target ensemble's eval mode and the shared hyperparameters. The
tests copy reference weights into the port and replace torch's samplers with
deterministic stand-ins.

The suite is collected only when `TDMPC2_REF` is set. It must run under the reference's
pinned versions, from an interpreter that has them and imports this checkout's `src`.

```bash
uv venv /tmp/refenv --python 3.12
uv pip install --python /tmp/refenv/bin/python "torch==2.7.1" "torchvision==0.22.1" \
    "tensordict==0.8.3" numpy omegaconf hydra-core einops pytest tqdm
git clone https://github.com/nicklashansen/tdmpc2 /tmp/tdmpc2-ref && git -C /tmp/tdmpc2-ref checkout e9f5932
TDMPC2_REF=/tmp/tdmpc2-ref/tdmpc2 /tmp/refenv/bin/python -m pytest tests/parity -q -p no:cacheprovider
```

## Entry points

- `projects/tdmpc2/train.py` trains a model. Pick the data with `env=<name>
  dataset=<name>`.
- `projects/tdmpc2/train_decoder.py` fits a decoder probe with the `transposed_conv`
  head. Pass `ckpt_path=<trained tdmpc2 checkpoint>`.
- `projects/tdmpc2/plan.py` evaluates a checkpoint with `planner=mppi` and
  `agent=planner`. Its default is `decode_for_viz: false`. Set it to true only for a
  checkpoint that carries a decoder probe.
