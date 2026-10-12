# TD-MPC2

The second world-model family: the architecture, training objective, and
planner of Hansen et al., "TD-MPC2: Scalable, Robust World Models for
Continuous Control" (ICLR 2024) — trained offline and goal-conditioned on the
same trajectory datasets as the JEPA world models, and evaluated under the
same goal protocol. Where the JEPA latent is shaped by self-supervised
prediction alone, this latent is additionally shaped by reward and value
gradients.

The composition rule is the same as in
[docs/design/world-model.md](../../docs/design/world-model.md):
**techniques are swappable components selected by config** — every extension
point is "implement one contract + add one yaml".

## Composition

A `TDMPC2` (`jepa_agent/models/tdmpc2/`) is assembled from two swappable
components plus three fixed heads over the latent:

```
obs {visual} ──► encoder (trunk -> SimNorm latent) ──► z          [swappable trunk]
z, a ──► predictor (MLPPredictor) ──► z'                          [swappable]
z, a, z_g ──► reward head ──► r̂        (symlog two-hot bins)
z, a, z_g ──► Q ensemble  ──► Q̂        (symlog two-hot bins; EMA targets)
z,    z_g ──► policy prior ──► π(a)    (squashed Gaussian, ±action_bound)
```

The latent is simplicial-normalized (`SimNorm`: softmax over groups of
`simnorm_dim` units). Heads are LayerNorm+Mish MLPs; reward and Q are
discrete regression over symlog-spaced bins (`two_hot` / `expected_value` /
`soft_ce`). Reward, Q, and the policy condition on a goal latent `z_g` from
the same encoder; the dynamics are goal-free. One latent step = one
frameskip action. The model works in the original's [-1, 1] action range:
normalized fs actions are divided by `action_scale` (3) on the way in and
multiplied back on the way out, and the policy and planner bound them to
`action_bound` (1).

`build_tdmpc2(config, action_dim, proprio_dim)` derives every dependent
quantity and injects it into the components — the encoder receives
`latent_dim`, `simnorm_dim` (its trunk recipe carries `image_size`); the
predictor receives `num_tokens`, `dim`, `action_emb_dim` like every predictor
— so component configs carry only their own hyperparameters. `proprio_dim` is the checkpoint builder's
signature: TD-MPC2 sees pixels only (the datasets it trains on carry no
proprioception), so it is ignored.

Component attribute names (`encoder`, `predictor`, `reward_head`, `qs`,
`target_qs`, `policy`) are a stable contract: checkpoint keys map onto them
directly.

The package mirrors the repo's package-per-domain layout —
`models/tdmpc2/{math,encoders,model}.py`: the symlog two-hot
discrete-regression math, `TDMPC2Encoder` with its `ConvTrunk` plus TD-MPC2's
own layers (`SimNorm`, the shift augmentation; the `NormedLinear` / `mlp`
blocks are shared in `models/layers.py`), and the composed model with `build_tdmpc2`; the predictor
is the shared `MLPPredictor` (`models/predictors/mlp.py`).
Every public name is re-exported from the package, so import paths and hydra
`_target_`s are stable.

## The two component interfaces

### Encoder — `tdmpc2/encoder`

`TDMPC2Encoder` (`models/tdmpc2/encoders.py`) is a repo `Encoder`
(`models/base.py`) that emits one SimNorm token per frame: obs dict
`(b, t, ...)` -> `(b, t, 1, latent_dim)`, so `emb_dim = latent_dim`,
`num_tokens = 1`, and the shared head factory and `split` treat the latent like
any other. It reads pixels only (`obs[Modality.VISUAL]`, as the dataset
transform yields them), runs them through a visual `trunk` and flattens the
trunk's tokens. With `direct: true` (the default `conv512`) SimNorm applies to
the flattened features themselves, as the original's pixel encoder does; other
trunks are projected through two `NormedLinear` layers to the SimNorm latent.
The dynamics, value heads, trainer, and MPPI consume it flattened:
`encode(obs).flatten(2)` -> `(B, T, latent_dim)`.

The trunk is the swappable part, any visual `Encoder`:

- `conv512` (default, `Conv512Trunk`) — the original's pixel path at 224 px: five
  stride-2 convs that flatten a frame to exactly 512 features, SimNorm applied
  directly (no projection, no LayerNorm), random-shift augmentation always on.
  Offline, a normalized projection between the conv features and SimNorm can
  collapse to a constant latent; this design has none.
- `conv` (`ConvTrunk`) — the original's four-conv stack at 224 px (18432
  features), projected by the two-layer tail.
- `dino` — the JEPA arms' `dino_channel` stack (frozen DINOv2-S/14 + trainable
  `ChannelProjector` on the 196px grid), so both families see identical visual
  features. No shift augmentation: a pixel shift under a frozen backbone
  changes tokens nonlinearly.

```bash
python projects/tdmpc2/train.py                                   # conv512
python projects/tdmpc2/train.py tdmpc2/encoder@model.encoder=dino # frozen DINO
```

*Add a new trunk*: any `Encoder` recipe works — add
`configs/tdmpc2/encoder/<name>.yaml` with `TDMPC2Encoder` over it (the trunk
node carries `image_size: ${model.image_size}`), select it with
`tdmpc2/encoder@model.encoder=<name>`. Nothing else changes — training,
planning, and checkpointing see only the latent.

### Predictor — `tdmpc2/predictor`

The latent dynamics is a repo `Predictor`: `mlp` (default) is the shared
`MLPPredictor` (`models/predictors/mlp.py`), a per-step MLP over the flattened
tokens and action tokens with `num_hist = num_pred = 1` and a SimNorm output —
the original LayerNorm+Mish MLP. The action tokenizer is an identity that only
divides by `action_scale`, so `predict` and `rollout` take normalized fs actions
and the shared GD/CEM planners can drive the dynamics unchanged;
`TDMPC2.next(z (B, latent_dim), a (B, action_dim)) -> (B, latent_dim)` is the
flat per-step form the trainer and MPPI use, with `a` already in model units.

*Add a new predictor*: any `Predictor` recipe works — add
`configs/tdmpc2/predictor/<name>.yaml`, select it with
`tdmpc2/predictor@model.predictor=<name>`. A history-conditioned predictor
raises `num_hist`; the trainer's `next` assumes one step from one frame.

## Training (`training/train_tdmpc2.py`)

Offline, from the shared trajectory datasets. `HindsightSlicerDataset`
slices horizon windows (H+1 frames at the fs stride, H fs actions) and
relabels each with a goal from its own future (up to
`goal_future_env_steps` past the window). Per-step rewards against the goal
state:

- `reward: sparse` — the env's own success criterion (`evaluate`), the
  same predicate evaluation uses;
- `reward: shaped` — negative z-scored state distance.

The update is the TD-MPC2 objective with temporal weighting `rho^t`: latent
consistency (predicted vs. encoded next latents, targets detached), reward
and TD-value soft cross-entropy (targets bootstrap through the EMA target
ensemble: `r + γ · min of two target Qs at π(z')`), and a separate policy
step maximizing scale-normalized Q with an entropy bonus. γ follows the
original's episode-length heuristic (`training.discount: auto`, 0.95 for the
100-step evaluation budget) and is recorded in the checkpoint. Windows never
cross episode ends; there are no terminal flags, so TD targets always
bootstrap.

## Planning (`planning/planners/mppi.py`)

MPPI behind `BasePlanner`: Gaussian samples around a running mean
plus `num_pi_trajs` policy-prior rollouts, scored by the imagined return
(discounted predicted rewards + terminal Q under the prior), mean/std refit
to softmax-weighted elites over `iterations`. The planner returns the
elite-weighted mean sequence and warm-starts from the agent's memo. It
discounts with the checkpoint's training discount (`planner.discount: null`,
filled by the planning runner from the checkpoint meta; a number overrides).
Unlike GD/CEM it needs no goal-image objective — the reward and value heads
carry the goal.

## Results

### OGBench point mazes

The defaults above (the `[-1, 1]` action range, the discount heuristic, the
`conv512` encoder, and the target ensemble in eval mode) were chosen on the five
OGBench point mazes (maze, arena, bottleneck, circle, spiral) at frameskip 1:
50 epochs at batch 256, checkpoints every 10 epochs, sparse reward, training
seeds 0 and 1, trained on a collection's expert / holdout / mixed / zeros regimes
and validated on its held-out `val-*` regimes. Evaluation: MPPI with the
`planner=mppi` settings, goals from the final states of the 20 held-out expert
episodes sampled to 60 episodes (`task_source=dset_final`), evaluation seed
100, 20 replans of 5 env steps. Success is the maze criterion. Numbers are means
over the 10 (maze, seed) cells: success of the final checkpoint, the mean over
the epoch-30/40/50 checkpoints, and the epoch-10 checkpoint. Every row includes
the target-ensemble fix; the overrides reproduce each row on the current
defaults.

| configuration | overrides | final | epochs 30-50 | epoch 10 |
|---|---|---|---|---|
| #33 with the target-ensemble fix (γ 0.99, actions in ±3, `conv`) | `model.action_bound=3.0 model.action_scale=1.0 training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.59 | 0.65 | 0.25 |
| discount heuristic alone | `model.action_bound=3.0 model.action_scale=1.0 tdmpc2/encoder@model.encoder=conv` | 0.75 | 0.70 | 0.20 |
| `[-1, 1]` action range alone | `training.discount=0.99 tdmpc2/encoder@model.encoder=conv` | 0.84 | 0.67 | 0.20 |
| both | `tdmpc2/encoder@model.encoder=conv` | 0.88 | 0.83 | 0.34 |
| **both + `conv512` (the defaults)** | none | **0.95** | **0.94** | **0.73** |

Re-evaluating the final checkpoints at the original's planning cadence
(`planner.horizon_env_steps=3 agent.n_taken_env_steps=1 max_replans=100`)
gives 0.52 / 0.75 / 0.70 / 0.87 / 0.93 for the same rows. A 3-frame stack on
the last row was tried and not adopted (0.83: without a normalization before
SimNorm the stacked input saturates it).

These evaluations counted success at any env step of an executed block
(`success_check=every_env_step`, the only check when they ran). The default is
now `block_end`, which judges the state each block ends in; re-evaluated on
this code, the maze seed-0 final checkpoint of the last row scores 0.75 under
either, as recorded.

One (maze, seed) cell:

```bash
python projects/tdmpc2/train.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> frameskip=1 training.seed=<0|1> training.epochs=50 \
    training.save_every_x_epoch=10 <row overrides>
python projects/tdmpc2/plan.py env=ogbench_point_<maze> dataset=ogbench_point_<maze> \
    dataset.data_path=<collection> 'dataset.val_splits=[val-expert]' \
    ckpt_path=<run>/checkpoints/model_latest.pt task_source=dset_final n_evals=60 seed=100 max_replans=20
```

### PushT

The same defaults on the config's default task, the DINO-WM `pusht_noise`
dataset (frameskip 5, 5 epochs at batch 256, sparse reward, training seeds 0 and
1), evaluated with `plan.py` at its PushT defaults: 50 goals taken 25 env steps
ahead in validation trajectories, 20 replans of 5 env steps, evaluation seed 100,
success at any env step (`success_check=every_env_step`; not re-measured under
`block_end`). Success of each epoch checkpoint, mean over the two seeds:

| configuration | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 |
|---|---|---|---|---|---|
| #33 as submitted (its head, no target-ensemble fix) | 0.00 | 0.03 | 0.20 | 0.28 | 0.25 |
| #33's configuration with the target-ensemble fix | 0.05 | 0.11 | 0.13 | 0.21 | 0.29 |
| **the defaults** | **0.27** | **0.36** | **0.40** | **0.36** | **0.32** |

The defaults learn faster and are stable across seeds (at or above 0.30 from
epoch 2 in both seeds, where each #33 row has one seed near zero through epoch 2
or 3); the target-ensemble fix alone changes nothing measurable. Every row caps
at 0.3 to 0.45, and a dense reward does not lift that (`training.reward=shaped`
on the defaults scores 0.32 to 0.44 per checkpoint while bringing the agent much
closer to the goal on its failures), so the ceiling is the precision of the block
pose through the latent rather than the sparse objective. With 50 goals a cell is
noisy to about ±0.07. The #33 rows use `tdmpc2/encoder@model.encoder=conv
model.action_bound=3.0 model.action_scale=1.0 training.discount=0.99` on this
code and the #33 head as is; PushT needs no overrides beyond
`dataset.data_path=<pusht_noise>` and `training.seed=<seed>`.

## Reference parity (`tests/parity/`)

`tests/parity/test_parity.py` checks the port numerically against
[nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) at `e9f5932`:
the discrete-regression math, the MLP blocks and their init, the shift
augmentation and conv stack at 64 px, the encoder tails, the policy prior, the
value heads and return estimate, the MPPI fitted mean, the running scale, one
full training step, the target ensemble's eval mode, and the shared
hyperparameters (reference weights are copied into the port and torch's samplers
are replaced by deterministic stand-ins). The suite is collected only when
`TDMPC2_REF` is set and must run under the reference's pinned versions, from an
interpreter that has them and imports this checkout's `src`:

```bash
uv venv /tmp/refenv --python 3.12
uv pip install --python /tmp/refenv/bin/python "torch==2.7.1" "torchvision==0.22.1" \
    "tensordict==0.8.3" numpy omegaconf hydra-core einops pytest tqdm
git clone https://github.com/nicklashansen/tdmpc2 /tmp/tdmpc2-ref && git -C /tmp/tdmpc2-ref checkout e9f5932
TDMPC2_REF=/tmp/tdmpc2-ref/tdmpc2 /tmp/refenv/bin/python -m pytest tests/parity -q -p no:cacheprovider
```

## Checkpoints

Format v2 with `kind="tdmpc2"`: per-component state dicts under the stable
attribute names (plus `heads` when a decoder probe was fitted), plus the
resolved `model` config node.
`models/checkpoint.py:MODEL_KINDS` maps kinds to builders and component
lists; `load_model(path)` rebuilds any kind, so evaluation code is
family-agnostic.

## Decoder probe (`training/train_decoder.py`)

TD-MPC2 trains no decoder. To visualize what the model imagines, the shared
decoder probe fits a single-token pixel decoder head (`model/head@decoder=
transposed_conv`, the project default) *afterwards* on a trained checkpoint:
encoder latents are detached (the
random-shift augmentation stays on, as in the original, so probe latents come
from shifted frames exactly like the planner's), so the probe cannot change
the representation or the planner — a decoder checkpoint plans exactly
like the checkpoint it was fitted on. The output is a `kind="tdmpc2"`
checkpoint with a `heads` component and the `heads.decoder` node added to its
model config; `load_model` rebuilds it with the decoder attached and
`plan.py ... decode_for_viz=true` renders the decoder pane of the rollout
videos.

```bash
python projects/tdmpc2/train_decoder.py ckpt_path=/path/model_100.pt env=<name> dataset=<name>
python projects/tdmpc2/plan.py ckpt_path=<run>/checkpoints/model_latest.pt decode_for_viz=true
```

`objective.losses.pred_recon_mse.weight=<w> training.horizon=<H>` also fits the
head on the model's own H-step rollouts; off by default, since a decoder
trained on predictions hides prediction error.

Contract: the repo's `Decoder` head over `encoder.split(z)`, the one-token view
`{visual: (B, T, 1, latent_dim)}` -> `(B, T, 3, H, W)`; the shared head factory
sizes it from the encoder's `emb_dim` (= `latent_dim`). `decode` returns the
head's frames in the shared transform's `[-1, 1]` range, unclamped like the JEPA
decoder heads; the video writer clips when it renders.

## Consumers

The model is a `WorldModel` (`models/base.py`): `encode` + `encoder.split`,
`rollout`, `heads` and `decode` when a decoder probe is attached,
`num_hist = 1`. The session,
driver, reports, and metrics are the shared goal protocol of
[docs/design/agents.md](../../docs/design/agents.md), and representation
probes treat it like any world model.

## Assembly

- Train: `projects/tdmpc2/train.py` (extends `base/train_tdmpc2`; pick data
  with `env=<name> dataset=<name>`).
- Fit a decoder probe: `projects/tdmpc2/train_decoder.py` (the shared
  `base/train_decoder` with the `transposed_conv` head;
  `ckpt_path=<trained tdmpc2 checkpoint>`).
- Evaluate: `projects/tdmpc2/plan.py` — `planner=mppi`, `agent=planner`,
  `decode_for_viz: false` unless the checkpoint carries a decoder probe.
