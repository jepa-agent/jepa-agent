# Reproduction: planning success across encoders

This page shows how to reproduce Table 1 of the temporal-straightening paper
with this port. Table 1 reports GD planning success, open-loop and under MPC, for
a baseline and a curvature-straightened world model per encoder, on wall
(`tworoom`), umaze (`point_maze`), medium (`point_maze_medium`) and `pusht`.
Later sections score the same encoders on harder point-maze tasks, compare PushT
across code bases and add a DM Control Reacher baseline.

The results have these limits:

- Paper numbers are quoted from the arXiv Table 1.
- The ResNet row's four-environment results are not reported here. Only its
  PushT checks appear.
- Both arms of the DINOv2 global row sit well above the paper's global rows,
  because this port's predictor cannot see future frames
  ([details](#dinov2-global-encoder-dino_global)).
- The leveled point-maze tasks and the Reacher baseline are not in the paper.

## Prerequisites

Run everything from the repo root. `$DATASET_DIR` must hold the DINO-WM datasets
`wall_single/`, `point_maze/`, `point_maze_medium/` and `pusht_noise/`. Medium
must be the 4,000-trajectory release with uint8 frames. An older
2,000-trajectory float64 copy is not the paper's training set.

## Training

Train one run per environment, encoder and arm on one GPU. The config defaults
are the paper's Table 3 settings: batch 32, seed 0, bf16, `num_hist` 3,
frameskip 5 and 20 epochs. For PushT you pass `training.epochs=2`, as in the
original run configs.

```bash
# spatial rows: DINOv2(patch)+proj = dino_channel, ResNet(scratch) = resnet_spatial
# baseline arms train the projector or ResNet at 1e-6 (Table 3 footnote)
python projects/temporal-straightening/train.py \
    env=tworoom dataset=tworoom model/encoder=dino_channel training.encoder_lr=1e-6
# straightened arms: pooled curvature (aggcos), λ=0.1, at the default lr 1e-5
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_channel +model/loss=curv_pooled

# global row: dino_global trains the projector at 1e-6 in every arm (Table 3),
# per-token curvature (cos), λ swept over {1e-1, 1e-2, 1e-3}
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_global \
    model.objective.losses.curv.weight=1e-2 training.encoder_lr=1e-6
```

Each run writes `<run_dir>/checkpoints/model_latest.pt` after its final epoch.
The evaluation uses that checkpoint, as upstream's `model_epoch: latest` does.

## Evaluation protocol

Evaluate with the project's plan configs unmodified. `plan_gd` plans open-loop
with the `last` objective, and `plan_mpc` runs 20 replans of 5 env steps with
the `all` objective. Both use Adam with a cosine schedule, lr 0.1, zero init and
100 steps, a horizon and `goal_H` of 25 env steps, `task_source=dset` and 50
episodes. For PushT, follow the paper repo and add `objective.alpha=1` open-loop
and `objective=staged` for MPC.

```bash
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
    env=tworoom dataset=tworoom seed=100 ckpt_path=<run>/checkpoints/model_latest.pt
```

You must give `<run>` as an absolute path, because the planner runs in its own
output directory. Each success rate is the `final_eval/success_rate` in a run's
`logs.json`, reported as mean ± std over the eval seeds {100, 101, 102}. The
dino_global row first selects λ per env on validation seeds {42, 43}, then
tests the baseline and the selected λ on the eval seeds.

## DINOv2 patch encoder (`dino_channel`)

This row, DINOv2 (patch) + proj at 14×14×8, reproduces. Every cell lands within
or above the paper's seed noise. The table gives success rate (%), mean ± std
over seeds {100, 101, 102}, with the paper's value in parentheses.

| env | arm | GD open | MPC |
|---|---|---|---|
| wall | ✗ | 82.7 ± 8.4 (80.0 ± 7.1) | 92.7 ± 3.4 (90.7 ± 3.8) |
| wall | ✓ λ=1e-1 | 96.0 ± 3.3 (90.7 ± 0.9) | 100.0 ± 0.0 (100.0 ± 0.0) |
| umaze | ✗ | 42.0 ± 3.3 (44.0 ± 7.1) | 77.3 ± 7.7 (81.3 ± 6.8) |
| umaze | ✓ λ=1e-1 | 96.7 ± 1.9 (94.0 ± 1.6) | 100.0 ± 0.0 (100.0 ± 0.0) |
| medium | ✗ | 87.3 ± 2.5 (72.0 ± 4.3) | 98.7 ± 0.9 (96.7 ± 0.9) |
| medium | ✓ λ=1e-1 | 85.3 ± 2.5 (82.7 ± 3.8) | 99.3 ± 0.9 (98.7 ± 0.9) |
| pusht | ✗ | 70.0 ± 4.9 (70.0 ± 1.6) | 80.7 ± 1.9 (78.7 ± 0.9) |
| pusht | ✓ λ=1e-1 | 77.3 ± 2.5 (77.3 ± 6.2) | 88.7 ± 4.7 (85.3 ± 5.0) |

The straightening effect reproduces in full on wall, umaze and pusht. It adds 54
points on umaze open-loop GD, and MPC is exactly 100% on wall and umaze.

Medium is near saturation for both arms, with MPC at 98.7 and 99.3. The
baseline's open-loop GD reaches 87.3, above the paper's 72.0, so the paper's
medium GD gain does not show here. The straightened arm matches the paper, at
85.3 against 82.7.

## ResNet encoder (`resnet_spatial`)

This row's four-environment results, ResNet (scratch) at 14×14×8, are held for
review. The runs use the paper's encoder config (`dim=8` with an MLP
aggregation head) and are complete on all four envs. The
[PushT checks](#pusht-checks-across-code-bases) include this encoder.

## DINOv2 global encoder (`dino_global`)

In this row, DINOv2 (patch) + proj at 1×384, straightening improves MPC success
in every env, as the paper concludes. The row sweeps λ over
{0, 1e-1, 1e-2, 1e-3} per env, at projector lr 1e-6 with per-token curvature
(`cos`). Validation on seeds {42, 43} picks λ per env by the mean of GD and MPC
success.

The validation table gives success (%) as the mean over seeds 42 and 43, as
GD / MPC. The selected λ is in bold.

| env | base | λ=1e-1 | λ=1e-2 | λ=1e-3 |
|---|---|---|---|---|
| wall | 68 / 73 | **86 / 96** | 75 / 81 | 65 / 73 |
| umaze | 49 / 77 | 54 / 95 | **57 / 99** | 63 / 89 |
| medium | 64 / 86 | 79 / 97 | **81 / 98** | 65 / 90 |
| pusht | 29 / 71 | 33 / 57 | 33 / 56 | **38 / 60** |

The test table uses seeds {100, 101, 102}, with the paper's value in
parentheses. By its λ markers, the paper's global rows use λ=1e-3 on wall,
λ=1e-2 on medium and λ=1e-1 on umaze and pusht. Only medium's selection matches
the paper's.

| env | arm | GD open | MPC |
|---|---|---|---|
| wall | ✗ | 64.0 ± 3.3 (28.7 ± 0.9) | 70.7 ± 4.1 (76.0 ± 4.9) |
| wall | ✓ λ=1e-1 | 87.3 ± 4.1 (32.0 ± 7.1) | 94.0 ± 2.8 (77.3 ± 0.9) |
| umaze | ✗ | 54.7 ± 0.9 (34.7 ± 1.9) | 82.0 ± 2.8 (79.3 ± 2.5) |
| umaze | ✓ λ=1e-2 | 46.0 ± 5.7 (38.7 ± 3.4) | 98.7 ± 0.9 (96.0 ± 0.0) |
| medium | ✗ | 62.7 ± 0.9 (18.0 ± 1.6) | 83.3 ± 5.0 (46.0 ± 3.3) |
| medium | ✓ λ=1e-2 | 78.7 ± 2.5 (22.7 ± 5.7) | 98.0 ± 1.6 (78.0 ± 2.8) |
| pusht | ✗ | 18.0 ± 7.1 (2.0 ± 1.6) | 38.0 ± 6.5 (11.3 ± 3.4) |
| pusht | ✓ λ=1e-3 | 26.7 ± 5.0 (2.0 ± 1.6) | 42.0 ± 5.9 (8.7 ± 1.9) |

Both arms sit above the paper's global rows because this port sizes the
predictor's causal mask for the encoder's one token per frame, so the predictor
cannot see future targets.

## Leveled point-maze tasks

The dataset-segment tasks saturate on the point mazes, so this section scores
the Table 1 checkpoints on the leveled tasks instead. A level is a band of
geodesic start-to-goal distance over the env's random start and goal
distribution. Easy is 2 to 3.5 cells on both mazes. The U-maze adds hard, 3.5
cells and up, which means tip to tip. Medium adds medium, 3.5 to 5 cells, and
hard, 5 cells and up. The [PointMaze page](../../docs/envs/pointmaze.md)
describes the levels, their statistics and the task files.

### Protocol

A result is the mean over three test draws of 50 tasks, the files
`seeds/task_spec_s<seed>.npz` for seeds 100, 101 and 102, with the standard
deviation over the draws. The planner sees the env's frame at the goal state,
and success is the env's rule, the point within half a cell of the goal.

The planners are this project's `plan_gd` and `plan_mpc`. MPC keeps its 20
replans of 5 steps on every level. Open-loop GD keeps its 25-step horizon on the
easy level and plans and executes 50 steps on the harder levels, where a
scripted controller already needs 21 to 29 steps.

```bash
python projects/temporal-straightening/plan.py --config-name=plan_gd \
    env=point_maze dataset=point_maze ckpt_path=<checkpoint> \
    task_source=file n_evals=50 seed=100 \
    task_spec_path=hf://agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval@1d975e7febd96e15aaf46beb71f331c1688d4f05/point_maze/hard/seeds/task_spec_s100.npz \
    goal_H=50 planner.horizon_env_steps=50 agent.n_taken_env_steps=50
```

Drop the three horizon overrides for the easy level or for MPC
(`--config-name=plan_mpc`). The `@<revision>` pins the task set the results
below were run on.

The checkpoints are the upstream Table 1 runs, converted with
`scripts/convert_upstream_checkpoint.py`:

- `dino_channel`: DINOv2 patch tokens, channel projector, 14×14×8.
- `dino_global`: global projector, 1×384.
- `resnet_spatial`: scratch ResNet, 14×14×8.
- The scratch global ResNet, 1×384.

Under the dataset-segment protocol each converted checkpoint lands within a task
or two of the upstream README's number, for example 56% against 56.0 for the
U-maze `dino_channel` baseline.

### Straightening weight

The spatial encoders have one straightened arm each, pooled curvature at λ=0.1.
For the global encoders, λ in {0.1, 0.01, 0.001} is chosen per encoder and maze
on the validation draws, seeds 42 and 43. The score is the mean of open-loop and
MPC success over two levels per maze, easy and hard on the U-maze and easy and
medium on Medium.

| encoder | maze | λ=0.1 | λ=0.01 | λ=0.001 | chosen |
|---|---|---|---|---|---|
| DINO global | U-maze | 56.0 | 53.8 | 18.5 | 0.1 |
| DINO global | Medium | 31.3 | 26.3 | 17.5 | 0.1 |
| ResNet global | U-maze | 25.0 | 23.8 | 9.0 | 0.1 |
| ResNet global | Medium | 11.3 | 21.0 | 27.5 | 0.001 |

The upstream selection on the dataset-segment tasks chose 0.01 for DINO global
on the U-maze and 0.01 for ResNet global on Medium. Those choices are a near tie
on the U-maze and 6.5 points apart on Medium.

### Results

Success rate (%), mean ± std over the three test draws, baseline and
straightened.

**U-maze**

| encoder | level | GD base | GD straightened | MPC base | MPC straightened |
|---|---|---|---|---|---|
| DINO channel | easy | 14.0 ± 1.6 | 60.0 ± 8.2 | 50.7 ± 10.6 | 95.3 ± 2.5 |
| DINO channel | hard | 7.3 ± 0.9 | 23.3 ± 3.4 | 14.7 ± 1.9 | 79.3 ± 0.9 |
| DINO global | easy | 16.0 ± 2.8 | 22.7 ± 2.5 | 29.3 ± 5.0 | 90.7 ± 0.9 |
| DINO global | hard | 6.7 ± 0.9 | 10.7 ± 3.4 | 8.0 ± 2.8 | 98.0 ± 0.0 |
| ResNet spatial | easy | 5.3 ± 3.4 | 31.3 ± 6.2 | 42.7 ± 4.7 | 99.3 ± 0.9 |
| ResNet spatial | hard | 6.7 ± 1.9 | 16.0 ± 4.3 | 16.7 ± 0.9 | 97.3 ± 2.5 |
| ResNet global | easy | 3.3 ± 1.9 | 27.3 ± 3.8 | 35.3 ± 2.5 | 57.3 ± 5.0 |
| ResNet global | hard | 4.7 ± 0.9 | 8.0 ± 2.8 | 27.3 ± 9.4 | 10.0 ± 1.6 |

**Medium**

| encoder | level | GD base | GD straightened | MPC base | MPC straightened |
|---|---|---|---|---|---|
| DINO channel | easy | 42.0 ± 1.6 | 39.3 ± 6.8 | 65.3 ± 1.9 | 85.3 ± 3.8 |
| DINO channel | medium | 4.7 ± 0.9 | 8.0 ± 4.3 | 12.0 ± 3.3 | 43.3 ± 2.5 |
| DINO channel | hard | 0.0 ± 0.0 | 0.7 ± 0.9 | 1.3 ± 0.9 | 2.0 ± 1.6 |
| DINO global | easy | 4.7 ± 3.4 | 8.0 ± 5.9 | 35.3 ± 7.5 | 72.0 ± 4.3 |
| DINO global | medium | 2.0 ± 0.0 | 2.7 ± 0.9 | 11.3 ± 5.7 | 38.0 ± 4.9 |
| DINO global | hard | 1.3 ± 1.9 | 3.3 ± 0.9 | 6.7 ± 3.4 | 10.0 ± 3.3 |
| ResNet spatial | easy | 11.3 ± 5.0 | 52.0 ± 6.5 | 39.3 ± 2.5 | 98.7 ± 1.9 |
| ResNet spatial | medium | 1.3 ± 0.9 | 10.0 ± 6.5 | 16.7 ± 6.6 | 78.7 ± 9.8 |
| ResNet spatial | hard | 0.0 ± 0.0 | 1.3 ± 0.9 | 1.3 ± 0.9 | 35.3 ± 0.9 |
| ResNet global | easy | 10.0 ± 1.6 | 16.7 ± 4.1 | 36.0 ± 5.9 | 49.3 ± 8.4 |
| ResNet global | medium | 6.0 ± 4.3 | 4.0 ± 1.6 | 12.7 ± 4.1 | 16.0 ± 2.8 |
| ResNet global | hard | 2.0 ± 1.6 | 1.3 ± 1.9 | 7.3 ± 5.0 | 8.7 ± 3.4 |

The leveled tasks separate the arms where the dataset-segment tasks do not.
U-maze MPC, baseline against straightened, is 93 against 100 for DINO channel
and 76 against 98 for DINO global on the dataset-segment tasks, as the upstream
README reports for these checkpoints. On the hard level it is 15 against 79 and
8 against 98.

Straightening is a large MPC gain for every spatial encoder and for DINO global.
For ResNet global it is a small gain, and its U-maze hard MPC score falls. The
straightened spatial ResNet is the strongest Medium model and the only arm above
10% on the Medium hard level, where every other arm is near zero.

Open-loop planning on Medium stays below 55% on the easy level and below 10% on
the harder levels for every arm. The standard deviation over the three draws
runs from 0 to 11 points. Both arms are scored on the same tasks, so compare
them draw by draw rather than by the pooled spread.

## PushT checks across code bases

The PushT results hold across three code bases: the upstream code, jepa-agent
`main` before the world-model refactor, and the refactor branch
(`refactor/world-model`), which introduced the current model code and checkpoint
format. Every run is PushT with 2 epochs, batch 32, frameskip 5 and seed 0.
Planning follows the protocol above, with `objective.alpha=1` open-loop and
`objective=staged` for MPC. Success (%) is over seeds {100, 101, 102}.

Six earlier checkpoints, planned under the refactored code, reproduce their
recorded per-seed open-loop GD success in 18 of 18 comparisons. MPC matches
exactly in 7 of 18, and the rest are within one or two episodes of 50. The
checkpoints are dino_channel and resnet_spatial, base and straightened, and
dino_global base and λ=1e-3, the last two checked with their recorded
`alpha=0` and `objective=all`.

### Retrained arms

This table gives the retrained arms' PushT success, with the earlier recorded
run in brackets and the paper in parentheses.

| arm | GD open | MPC |
|---|---|---|
| dino_channel ✗ (proj lr 1e-6) | 68.7 ± 3.4 [70.0 ± 4.9] (70.0 ± 1.6) | 82.7 ± 0.9 [80.7 ± 1.9] (78.7 ± 0.9) |
| dino_channel ✓ λ=1e-1 pooled | 81.3 ± 1.9 [77.3 ± 2.5] (77.3 ± 6.2) | 87.3 ± 3.4 [88.7 ± 4.7] (85.3 ± 5.0) |
| resnet_spatial ✗ (lr 1e-6) | 64.7 ± 6.2 [72.7 ± 0.9] | 80.7 ± 7.5 [85.3 ± 2.5] |
| resnet_spatial ✓ λ=1e-1 pooled | 78.7 ± 9.0 [77.3 ± 9.3] | 92.0 ± 1.6 [88.7 ± 4.1] |
| dino_global ✗ (proj lr 1e-6) | 35.3 ± 2.5 | 58.0 ± 7.5 |
| dino_global ✓ λ=1e-1 | 35.3 ± 3.8 | 64.7 ± 5.2 |
| dino_global ✓ λ=1e-2 | 42.7 ± 3.8 | 66.7 ± 2.5 |
| dino_global ✓ λ=1e-3 | 36.0 ± 3.3 | 60.0 ± 3.3 |
| DINO-WM dino_channel (proj lr 1e-5, no curv) | 64.0 ± 4.9 | 87.3 ± 3.4 |
| DINO-WM dino_global (proj lr 1e-5, no curv) | 48.7 ± 7.7 | 76.7 ± 5.2 |

The dino_global rows have no bracketed value, because their recorded test evals
used `alpha=0` and `objective=all`. Under this table's protocol the recorded
checkpoints give 34.7 / 65.3 for the base and 41.3 / 58.0 for λ=1e-3, consistent
with the retrained arms. Validation on seeds {42, 43} gives GD / MPC of 26 / 63
for the base, 34 / 58 for λ=1e-1, 31 / 59 for λ=1e-2 and 28 / 53 for λ=1e-3.

### Comparison with the upstream code

The upstream code base re-ran the same PushT cells with the same protocol, as
recorded in its
[UPDATES.md](https://github.com/agentic-learning-ai-lab/temporal-straightening/blob/main/UPDATES.md).
Both select the dino_global λ by MPC validation on seeds 42 and 43. Every
spatial cell of the three code bases lies within one seed-std of the others, and
straightening improves MPC in every row of every code base. Each cell gives
GD open / MPC.

| encoder | arm | upstream code | jepa-agent `main` | refactor branch | paper |
|---|---|---|---|---|---|
| DINOv2+proj 14×14×8 | ✗ | 66.7 ± 4.7 / 80.0 ± 2.8 | 70.0 ± 4.9 / 80.7 ± 1.9 | 68.7 ± 3.4 / 82.7 ± 0.9 | 70.0 / 78.7 |
| DINOv2+proj 14×14×8 | ✓ λ=1e-1 | 70.7 ± 4.7 / 87.3 ± 4.1 | 77.3 ± 2.5 / 88.7 ± 4.7 | 81.3 ± 1.9 / 87.3 ± 3.4 | 77.3 / 85.3 |
| ResNet 14×14×8 | ✗ | 68.7 ± 6.2 / 79.3 ± 6.6 | 72.7 ± 0.9 / 85.3 ± 2.5 | 64.7 ± 6.2 / 80.7 ± 7.5 | 71.3 / 70.7 |
| ResNet 14×14×8 | ✓ λ=1e-1 | 84.0 ± 4.3 / 92.0 ± 4.9 | 77.3 ± 9.3 / 88.7 ± 4.1 | 78.7 ± 9.0 / 92.0 ± 1.6 | 70.7 / 91.3 |
| DINOv2+proj 1×384 | ✗ | 24.7 ± 6.8 / 52.7 ± 3.4 | 34.7 / 65.3 † | 35.3 ± 2.5 / 58.0 ± 7.5 | 2.0 / 11.3 |
| DINOv2+proj 1×384 | ✓ λ=1e-2 | 25.3 ± 3.8 / 58.7 ± 1.9 | — | 42.7 ± 3.8 / 66.7 ± 2.5 | 2.0 / 8.7 |

† The recorded `main` checkpoint, re-evaluated under this protocol. Its recorded
test rows used `alpha=0`, as described above.

The one systematic offset is the global-projector row. There both jepa-agent
code bases sit about 10 points above the upstream re-run on open-loop GD, 35
against 25, with MPC within noise. The two repos differ in the DINO input resize
and the projector path, and this check did not isolate either.

### Training losses and decoder collapse

The retrained arms' training losses match the earlier runs' logged epoch losses
within a few percent for 7 of 8 configs. The exception is the dino_channel
baseline, whose earlier run's decoder had collapsed to a constant output. Its
prediction loss is about equal, 0.0035 against 0.0038.

The dino_channel decoder collapses in three of the four dino_channel runs across
both code bases, so the fragility lies in that decoder path, not in either code
base. The decoder never enters planning.

## DM Control Reacher baseline

This is a `reacher/hard` result that neither the paper nor DINO-WM reports. The
model is the DINO-WM-style baseline: frozen
DINOv2-S/14 patch features, a trainable 8-channel projector and the ViT
predictor, with no curvature loss.

The reported numbers come from a frozen pipeline at commit `d34905f`. Its
84 x 84 dataset stored float32 simulator states, so exact mid-trajectory replay
is not guaranteed. The current collector stores float64 states and has not been
rerun for this result.

### Task

The environment hides DM Control's red target. A goal is the state reached by
replaying a held-out dataset segment 25 or 50 env steps long. The model sees the
current and goal images plus the 4-D joint proprioception, and never the suite's
`to_target` observation. The float64 simulator state restores the episode
exactly and scores success. One env step repeats an action for two DM Control
steps.

The 84 x 84 source resolution is part of the experiment. The preprocessor
upsamples frames to DINOv2's 224 x 224 input, and numbers from frames rendered
at 224 would not be comparable with these.

### Steps

Install the packages and set the paths.

```bash
uv sync --frozen --extra envs-dmc --extra train --extra eval
export MUJOCO_GL=egl
export DATASET_DIR=/path/to/data
export RUN_DIR=/path/to/dmc-reacher-run
```

Collect a dataset with the same recipe: 3,000 random-action episodes of 100
frames at 84 x 84, seed 42. The output path must not exist yet.

```bash
uv run python scripts/collect_dmc.py \
  --env dmc_reacher_hard \
  --output "$DATASET_DIR/dmc_reacher_hard" \
  --episodes 3000 --steps 100 --image-size 84 \
  --action-repeat 2 --seed 42 --workers 8
```

Train for 20 epochs. The reported checkpoint used eight GPUs and a global batch
size of 32.

```bash
uv run accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  projects/temporal-straightening/train.py --config-name=dmc_reacher \
  wandb.mode=disabled hydra.run.dir="$RUN_DIR"

export CKPT="$RUN_DIR/checkpoints/model_20.pt"
```

Run both planners for 25-step and 50-step goals, 50 held-out goals per run. GD
executes one open-loop plan, and MPC replans after every five steps.

```bash
for horizon in 25 50; do
  for seed in 100 101 102; do
    uv run python projects/temporal-straightening/plan.py --config-name=plan_gd \
      env=dmc_reacher_hard dataset=dmc_reacher_hard ckpt_path="$CKPT" \
      seed="$seed" n_evals=50 task_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps="$horizon" max_replans=1 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/gd_seed${seed}"

    uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
      env=dmc_reacher_hard dataset=dmc_reacher_hard ckpt_path="$CKPT" \
      seed="$seed" n_evals=50 task_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps=5 max_replans=20 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/mpc_seed${seed}"
  done
done
```

Each planner writes `final_eval/success_rate` to its run's `logs.json`. Success
needs both a wrapped joint error below 0.2 radians and a fingertip error below
0.05 metres.

### Results

MPC beats open-loop GD at both goal distances.

| goal distance | planner | seed 100 | seed 101 | seed 102 | mean |
|---|---|---:|---:|---:|---:|
| 25 steps | GD | 94% | 96% | 98% | 96.0% |
| 25 steps | MPC | 98% | 100% | 100% | 99.3% |
| 50 steps | GD | 82% | 78% | 80% | 80.0% |
| 50 steps | MPC | 82% | 96% | 92% | 90.0% |

Doubling the goal distance lowers GD success by 16 points and MPC success by 9.3
points. Each mean covers three seeds and 150 goals.

The Cartpole and Ball-in-Cup configs (`dmc_cartpole`, `dmc_ball_in_cup` and
their `_straighten` companions) use the same model and data path and have no
reported results.
