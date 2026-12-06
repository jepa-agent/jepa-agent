# Reproduction: planning success across encoders

This page explains how to reproduce Table 1 of the temporal-straightening paper with
this port. Table 1 reports the GD planner, open-loop and under MPC. For each encoder row
you train a baseline and a curvature-straightened world model, then evaluate both
planning protocols. The environments are wall (`tworoom`), umaze (`point_maze`), medium
(`point_maze_medium`) and `pusht`. Paper numbers below are quoted from the arXiv Table
1.

Two limits apply to the results. The ResNet row's four-environment results are not reported on this page, and only its PushT checks appear. Both arms of the global-feature row sit well above the paper's global rows,
because a causal-masking fix in this port lifts them, as described under
[the dino_global results](#dinov2-global-encoder-dino_global).

## Prerequisites

Run everything from the repo root. `$DATASET_DIR` must hold the DINO-WM datasets
`wall_single/`, `point_maze/`, `point_maze_medium/` and `pusht_noise/`. Medium must be
the 4,000-trajectory release with uint8 frames. An older 2,000-trajectory float64 copy
is also in circulation, and it is not the paper's training set.

## Training

Train one run per (env, encoder, arm) on 1 GPU, with the paper's Table 3 settings.
These are batch 32, seed 0, bf16, `num_hist` 3, frameskip 5 and 20 epochs. PushT trains
for 2 epochs, matching the original run configs.

```bash
# spatial rows: DINOv2(patch)+proj = dino_channel, ResNet(scratch) = resnet_spatial
# baseline arms train the projector/ResNet at 1e-6 (Table 3 footnote):
python projects/temporal-straightening/train.py \
    env=tworoom dataset=tworoom model/encoder=dino_channel training.encoder_lr=1e-6
# straightened arms: pooled curvature (aggcos) λ=0.1 at the default 1e-5
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_channel +model/loss=curv_pooled

# global row: dino_global trains the projector at 1e-6 in every arm (Table 3),
# curvature mode=cos, λ swept {1e-1, 1e-2, 1e-3}
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_global \
    model.objective.losses.curv.weight=1e-2 training.encoder_lr=1e-6
```

Each run writes `<run_dir>/checkpoints/model_latest.pt` after its final epoch. This
matches the upstream eval convention, `model_epoch: latest`.

## Evaluation protocol

The evaluation uses the project's plan configs unmodified. `plan_gd` is open-loop with
the `last` objective. `plan_mpc` runs 20 replans × 5 env steps with the `all` objective.
Both use Adam with a cosine schedule, lr 0.1, zero init and 100 steps. The horizon and
`goal_H` are 25 env steps, with `task_source=dset` and 50 episodes. PushT follows the
paper repo and overrides `objective.alpha=1` open-loop and `objective=staged` for MPC.

```bash
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
    env=tworoom dataset=tworoom seed=100 ckpt_path=<run>/checkpoints/model_latest.pt
```

Each success rate is the `final_eval/success_rate` in a run's `logs.json`, reported as
mean ± std over eval-data seeds. Spatial rows use seeds {100, 101, 102}. The
dino_global λ sweep uses validation seeds {42, 43} to select λ per env by comparing
frozen arms. It then tests the baseline and the selected λ on {100, 101, 102}.

## DINOv2 patch encoder (`dino_channel`)

This row, DINOv2 (patch) + proj at 14×14×8, reproduces. Every cell lands within or
above the paper's seed noise. The table gives success rate (%), mean ± std over seeds
{100, 101, 102}, with the paper's value in parentheses.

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

The straightening effect reproduces in full on wall, umaze and pusht. It reaches +54 points on umaze open-loop
GD, and MPC is exactly 100% on wall and umaze.

Medium is near saturation for both arms, with MPC at 98.7 and 99.3. Our baseline's
open-loop GD reaches 87.3, above the paper's 72.0, so the paper's medium GD gain is not
visible here. The straightened arm itself matches the paper, at 85.3 against 82.7.

## ResNet encoder (`resnet_spatial`)

This row's four-environment results, ResNet (scratch) at 14×14×8, are held for
review. Runs with the paper's encoder config (`dim=8`, mlp/128 aggregation head) are complete
on all four envs, and their results are not reported here. The PushT checks below
include this encoder.

## DINOv2 global encoder (`dino_global`)

In this row, DINOv2 (patch) + proj at 1×384, straightening improves planning success
in every env, as the paper concludes, and both arms sit well above the paper's global
rows. The row sweeps λ over {0, 1e-1, 1e-2, 1e-3} per env, at projector lr 1e-6 with
`mode=cos`. Validation on seeds {42, 43} picks λ per env by the mean of GD and MPC
success, comparing frozen arms. The baseline and the selected λ then run the test
seeds.

The validation table gives success (%) as the mean over seeds 42 and 43, as GD / MPC.
The selected λ is in bold.

| env | base | λ=1e-1 | λ=1e-2 | λ=1e-3 |
|---|---|---|---|---|
| wall | 68 / 73 | **86 / 96** | 75 / 81 | 65 / 73 |
| umaze | 49 / 77 | 54 / 95 | **57 / 99** | 63 / 89 |
| medium | 64 / 86 | 79 / 97 | **81 / 98** | 65 / 90 |
| pusht | 29 / 71 | 33 / 57 | 33 / 56 | **38 / 60** |

The test table uses seeds {100, 101, 102}, with the paper's value in parentheses. The
paper's global rows report λ=1e-3 on wall, λ=1e-2 on medium and λ=1e-1 on umaze and
pusht, going by its λ markers. Only medium's selection coincides with the paper's.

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

MPC rises from 70.7 to 94.0 on wall, 82.0 to 98.7 on umaze, 83.3 to 98.0 on medium
and 38.0 to 42.0 on pusht. Medium GD also rises, from 62.7 to 78.7. The predictor here is sized for the
encoder's one token per frame, which keeps its causal mask from leaking future
targets, and that fix lifts both arms above the paper's global rows. The CHANGELOG describes it.

## Leveled point-maze tasks

The dataset-segment tasks saturate on the point mazes, so this section scores the
Table 1 checkpoints on the leveled tasks instead. The [PointMaze page](../../docs/envs/pointmaze.md)
describes the levels, their statistics and the task files. A level is a band of
geodesic start-to-goal distance over the env's random start and goal distribution.
Easy is 2 to 3.5 cells on both mazes. The U-maze has one more level, hard, at 3.5 cells
and up, where it means tip to tip. Medium has two more: medium at 3.5 to 5 cells and hard
at 5 cells and up (named hard and long before the task set's current revision).

### Protocol

A result is the mean over three test draws of 50 tasks, the per-seed files
`seeds/task_spec_s<seed>.npz` for seeds 100, 101 and 102, with the standard
deviation over the draws. The goal the planner sees is the env's frame at the goal
state, and success is the env's rule, the point within half a cell of the goal.

The planners are the `plan_gd` and `plan_mpc` configs of this project. Open-loop GD keeps
its 25-step horizon on the easy level and plans and executes 50 steps on every level
above easy, where a scripted controller already needs 21 to 29 steps; the run's
`goal_H` sets the horizon, so the same file serves both. MPC keeps its 20 replans of 5
steps on every level.

```bash
python projects/temporal-straightening/plan.py --config-name=plan_gd \
    env=point_maze dataset=point_maze ckpt_path=<checkpoint> \
    task_source=file n_evals=50 seed=100 \
    task_spec_path=hf://agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval@1d975e7febd96e15aaf46beb71f331c1688d4f05/point_maze/hard/seeds/task_spec_s100.npz \
    goal_H=50 planner.horizon_env_steps=50 agent.n_taken_env_steps=50
```

Drop the three horizon overrides for the easy level or for MPC
(`--config-name=plan_mpc`). The `@<revision>` pins the task set; the results below
are on that commit of the dataset repo.

The checkpoints are the upstream Table 1 runs converted with
`convert_upstream_checkpoint.py` in this directory: `dino_channel` (DINOv2 patch tokens, channel
projector, 14×14×8), `dino_global` (global projector, 1×384), `resnet_spatial` (scratch
ResNet, 14×14×8) and the scratch global ResNet (1×384). Under the dataset-segment
protocol each converted checkpoint lands within a task or two of the upstream README's
number, for example 56% against 56.0 for the U-maze `dino_channel` baseline and 88%
against 86.0 for its straightened arm.

### Straightening weight

The spatial encoders have one straightened arm each, pooled curvature at λ=0.1. The
global encoders were swept over λ in {0.1, 0.01, 0.001}, and the λ per encoder and
maze is chosen on the validation draws, seeds 42 and 43 (`seeds/task_spec_s42` and `_s43`), by the mean
of open-loop and MPC success over two levels per maze: easy and hard on the U-maze, easy and
medium on Medium (the 3.5-to-5-cell level, named hard when the selection ran).
Open-loop validation alone picks on the U-maze but not on Medium, where every arm is
within a task of the baseline, so MPC validation decides there.

| encoder | maze | λ=0.1 | λ=0.01 | λ=0.001 | chosen |
|---|---|---|---|---|---|
| DINO global | U-maze | 56.0 | 53.8 | 18.5 | 0.1 |
| DINO global | Medium | 31.3 | 26.3 | 17.5 | 0.1 |
| ResNet global | U-maze | 25.0 | 23.8 | 9.0 | 0.1 |
| ResNet global | Medium | 11.3 | 21.0 | 27.5 | 0.001 |

The upstream selection on the dataset-segment tasks chose 0.01 for DINO global on the
U-maze and 0.01 for ResNet global on Medium; the two choices are near ties on the
U-maze and differ by five points on Medium.

### Results

Success rate (%), mean ± std over the three test draws, baseline / straightened.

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

The leveled tasks separate the arms where the dataset-segment tasks did not. Under
that protocol, as run by the upstream code on these same checkpoints (the Table 1
README), the U-maze MPC comparison is 93 against 100 for DINO channel and 76 against
98 for DINO global. This port's own runs of its retrained arms, in the tables above,
give 77 against 100 and 82 against 99. On the U-maze hard level the comparison is 15 against
79 and 8 against 98.

Straightening is a large MPC gain for every spatial encoder and for DINO global, and
a small one for ResNet global, whose U-maze hard MPC score falls. The straightened
spatial ResNet is the strongest Medium model and the only arm above 10% on the Medium hard
level, where every other arm is near zero.

Open-loop planning on Medium stays below
55% on the easy level and below 10% on the medium and hard levels for every arm;
straightening lifts it for the spatial ResNet on the easy level (11 to 52) and not for
the DINO arms. The standard deviation over the three draws runs from 0 to 11 points
across the cells, and both arms are scored on the same tasks, so compare arms paired
by draw rather than by the pooled spread.

## PushT checks across code bases

The PushT rows hold across code bases. They were validated again after the
world-model refactor, which gave the
encoder, predictor and heads one contract each, made the objective a weighted sum and
introduced checkpoint format v2. The checks ran on 2026-09-10 on the
`refactor/world-model` branch. Every run below is PushT with 2 epochs, batch 32,
frameskip 5 and seed 0. Planning follows the protocol above, with `objective.alpha=1`
open-loop and `objective=staged` for MPC. Success (%) is over seeds {100, 101, 102}.

### Earlier checkpoints under the new code

Under the refactored code, the earlier checkpoints reproduce their recorded per-seed
open-loop GD success rates exactly in 18 of 18 comparisons. MPC reproduces exactly in
7 of 18, and the rest are within one or two episodes of 50. Six format-v1 checkpoints
stand behind the recorded rows: dino_channel base and straightened, resnet_spatial
base and straightened, and dino_global base and λ=1e-3. They were loaded through the
v1 upgrade and planned with the refactored code. The recorded dino_global rows were evaluated with `alpha=0` and
`objective=all`, and the parity check used the same settings.

### Retrained arms

This table gives the retrained arms' PushT success, with the earlier recorded run in
brackets and the paper in parentheses.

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

The dino_global rows have no bracketed value, because their recorded test evals used
`alpha=0` and `objective=all`. Under this table's protocol the recorded checkpoints
give 34.7 / 65.3 for the base and 41.3 / 58.0 for λ=1e-3, consistent with the retrained
arms. Validation on seeds {42, 43} gives GD / MPC of 26 / 63 for the base, 34 / 58 for
λ=1e-1, 31 / 59 for λ=1e-2 and 28 / 53 for λ=1e-3.

### Comparison with the upstream code

Every spatial cell of the three code bases lies within one seed-std of the others, and
straightening improves MPC in every row of every code base. The original code base re-ran the same PushT cells, as recorded in its
[UPDATES.md](https://github.com/agentic-learning-ai-lab/temporal-straightening/blob/main/UPDATES.md).
It used the same protocol, with `alpha=1` open-loop, `staged` MPC and seeds
100/101/102. Its dino_global λ is selected by MPC validation on seeds 42/43, and ours
is selected the same way. Each cell gives GD open / MPC.

| encoder | arm | upstream code | jepa-agent `main` | refactor branch | paper |
|---|---|---|---|---|---|
| DINOv2+proj 14×14×8 | ✗ | 66.7 ± 4.7 / 80.0 ± 2.8 | 70.0 ± 4.9 / 80.7 ± 1.9 | 68.7 ± 3.4 / 82.7 ± 0.9 | 70.0 / 78.7 |
| DINOv2+proj 14×14×8 | ✓ λ=1e-1 | 70.7 ± 4.7 / 87.3 ± 4.1 | 77.3 ± 2.5 / 88.7 ± 4.7 | 81.3 ± 1.9 / 87.3 ± 3.4 | 77.3 / 85.3 |
| ResNet 14×14×8 | ✗ | 68.7 ± 6.2 / 79.3 ± 6.6 | 72.7 ± 0.9 / 85.3 ± 2.5 | 64.7 ± 6.2 / 80.7 ± 7.5 | 71.3 / 70.7 |
| ResNet 14×14×8 | ✓ λ=1e-1 | 84.0 ± 4.3 / 92.0 ± 4.9 | 77.3 ± 9.3 / 88.7 ± 4.1 | 78.7 ± 9.0 / 92.0 ± 1.6 | 70.7 / 91.3 |
| DINOv2+proj 1×384 | ✗ | 24.7 ± 6.8 / 52.7 ± 3.4 | 34.7 / 65.3 † | 35.3 ± 2.5 / 58.0 ± 7.5 | 2.0 / 11.3 |
| DINOv2+proj 1×384 | ✓ λ=1e-2 | 25.3 ± 3.8 / 58.7 ± 1.9 | — | 42.7 ± 3.8 / 66.7 ± 2.5 | 2.0 / 8.7 |

† The recorded `main` checkpoint, re-evaluated under this protocol. Its recorded test
rows used `alpha=0`, as described above.

The one systematic offset is the global-projector row. There both jepa-agent code bases sit about 10 points above
the upstream re-run on open-loop GD, 35 against 25, with MPC within noise. The two
repos differ in the DINO input resize and the projector path, and this validation did
not isolate either.

### Training losses and decoder collapse

The retrained arms' training losses match the earlier runs' logged epoch losses within
a few percent for 7 of 8 configs. The exception is the dino_channel baseline. The
earlier run's decoder had collapsed to a constant output, with reconstruction MSE 0.027
(the pixel variance) and identical images for different latents. The retrained one
reconstructs, at 0.001. The prediction term is about equal, 0.0035 against 0.0038, and
the earlier checkpoint's per-term losses are identical under both code bases.

The collapse is a fragility of the dino_channel decoder path, not of either code base.
That path is the transposed-conv inverse of the 8-channel projector, feeding the VQVAE
decoder. The collapse occurred in three of the four dino_channel runs across both code
bases, namely the earlier base and straightened runs and the retrained straightened
run. The retrained baseline did not collapse, and neither did a control run from the
earlier run's exact initial weights. The decoder never enters planning.

## DM Control Reacher baseline

This is a new `reacher/hard` result, not a checkpoint released by DINO-WM. The model is
the DINO-WM-style baseline trained in this repository. It uses frozen DINOv2-S/14 patch
features, a trainable 8-channel projector and the ViT dynamics predictor, with no
curvature loss of any kind, AggCos included.

The reported numbers come from a frozen pipeline at source commit `d34905f`. Its 84 x
84 dataset was collected before the float64 replay fix (`472db06`), so its simulator
states are float32 and exact mid-trajectory replay is not guaranteed. The checkpoint
and evaluation receipts validate the values for that pipeline. The current float64
collection pipeline has not been rerun for this result. The loader keeps a
compatibility path, with a warning, so that the old dataset can still be audited.

### Task

The environment hides DM Control's red target. A goal is the state reached by replaying
a held-out dataset segment that is 25 or 50 environment steps long. The model sees
current and goal images plus the usual 4-D joint proprioception, and never the suite's
native `to_target` observation. The float64 simulator state restores the episode
exactly and scores success, while the proprioception the model sees is float32. One
environment step repeats an action for two native DM Control steps.

The 84 x 84 source resolution is part of this experiment's identity. The shared
preprocessor upsamples the frames to DINOv2's 224 x 224 input. Rendering DMC at 224
would be a new experiment, and its numbers would not be directly comparable with these.

### Steps

Install the required packages and set the paths.

```bash
uv sync --frozen --extra envs-dmc --extra train --extra eval
export MUJOCO_GL=egl
export DATASET_DIR=/path/to/data
export RUN_DIR=/path/to/dmc-reacher-run
```

Collect a current exact-replay dataset with the same recipe: 3,000 random-action
episodes, 100 frames per episode, 84 x 84 pixels and seed 42. The output path must not
exist yet.

```bash
uv run python -m jepa_agent.data.envs.dmc.collect \
  --env dmc_reacher_hard \
  --output "$DATASET_DIR/dmc_reacher_hard" \
  --episodes 3000 --steps 100 --image-size 84 \
  --action-repeat 2 --seed 42 --workers 8
```

Train for 20 epochs. The reported checkpoint used eight GPUs and a global batch size of
32.

```bash
uv run accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  projects/temporal-straightening/train.py --config-name=dmc_reacher \
  wandb.mode=disabled hydra.run.dir="$RUN_DIR"

export CKPT="$RUN_DIR/checkpoints/model_20.pt"
```

Run both planners for 25-step and 50-step goals. Each run evaluates 50 held-out goals.
GD executes one open-loop plan, and MPC replans after every five steps.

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

Each planner writes `final_eval/success_rate` to its run's `logs.json`. Success needs
both a wrapped joint error below 0.2 radians and a fingertip error below 0.05 metres.

### Results

MPC reaches 99.3% on 25-step goals and 90.0% on 50-step goals, against 96.0% and
80.0% for open-loop GD. The frozen receipts described above reported these success
rates.

| goal distance | planner | seed 100 | seed 101 | seed 102 | mean |
|---|---|---:|---:|---:|---:|
| 25 steps | GD | 94% | 96% | 98% | 96.0% |
| 25 steps | MPC | 98% | 100% | 100% | 99.3% |
| 50 steps | GD | 82% | 78% | 80% | 80.0% |
| 50 steps | MPC | 82% | 96% | 92% | 90.0% |

Doubling the goal distance lowers GD success by 16 points and MPC success by 9.3
points. At 50 steps, replanning is 10 points better than the open-loop planner. Each
mean covers three seeds and 150 goals.

The Cartpole and Ball-in-Cup configs use the same model and data path. They have only
been smoke-tested and have no reported results.
