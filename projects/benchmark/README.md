# Benchmark v0.5

Benchmark v0.5 compares five ways of training a JEPA world model on the same
planning tasks. Every model has a ResNet encoder trained from scratch on pixels,
with a single latent token of width 384, and is evaluated by closed-loop
planning. The checkpoints and the task files are pinned on the Hub, and
`benchmarks/v0.5.yaml` lists every suite, so each number can be rerun with
`ja bench`.

The Hub repos are private for now: the models are in one model repo,
`jepa-agent/ja-benchmark-v0.5`, under `<env>/<method>/`, and the task files
are in the dataset `jepa-agent/ja_benchmark`.

## Methods

| Method | Name in suites | Objective |
| --- | --- | --- |
| Stop-grad | `sg` | Prediction loss with a stop-gradient on the target latents |
| Stop-grad + straightening | `sg_str` | `sg` plus the temporal straightening term |
| SIGReg | `sigreg` | Online prediction with the SIGReg regularizer |
| SVReg | `svreg` | Online prediction with a sliced variance floor |
| Slow SVReg | `slow_svreg` | SVReg with slow latent channels and a gated predictor |

[docs/design/objectives.md](../../docs/design/objectives.md) defines each term.

## Environments and tasks

Each maze is evaluated on its hardest level. The first-person Medium
maze is also evaluated on its `easy` and `medium` levels, with the models
selected on `hard`.

| Name in suites | Environment | Tasks | Planner action bounds |
| --- | --- | --- | --- |
| `umaze` | PointMaze UMaze | `hard` leveled goals | none |
| `medmaze` | PointMaze Medium | `hard` leveled goals | none |
| `pusht` | PushT | `seg25`: goals 25 steps ahead in validation episodes | none |
| `cube` | OGBench Cube | `seg25`: goals 25 steps ahead, cube moves at least 4 cm (filters out trivial successes) | none |
| `reacher` | DM Control Reacher | `random`: random start and goal arm poses | ±1 |
| `egoumaze-<n>traj` | First-person UMaze | `hard` leveled goals | ±1 |
| `egomedmaze-<n>traj` | First-person Medium | `hard` leveled goals | ±1 |

The first-person mazes are a data-scaling series: `<n>` is the number of training
trajectories (1, 4, 8 or 16), with the same tasks for every `<n>`.

Cube and Reacher train on converted LeWM collections that are not on the Hub.
Their suites read `${DATASET_DIR}/cube_single_expert` and
`${DATASET_DIR}/dmc_reacher_hard_lewm`.

## Protocol

Every suite runs `plan.py` with `configs/plan_mpc.yaml`:

- closed-loop MPC with 20 replans of 5 env steps each;
- planner `gd` (Adam, 100 steps) or `cem` (200 samples, 10 iterations, 30 elites);
- 50 episodes for each of the task seeds 100, 101 and 102, with one task file per
  seed;
- success checked at the end of each executed block (`success_check: block_end`).
  `final_eval/success_rate_any_env_step` is logged beside it.

Seeds 100 to 102 are the test tasks.

## Model selection

Each method has a sweep of 4 encoder learning rates and, where it has a
regularizer, 3 weights. One model per environment and method is selected on
validation tasks, which are drawn the same way as the test tasks:

```text
score = mean success with the gd planner on task seeds 42 and 43
pick the model with the highest score
if several tie: pick the highest success on task seed 44
if they still tie: pick the smallest learning rate, then the smallest weight
```

Test seeds and the `cem` planner take no part in selection. The rule was fixed
after a first round of test results had been seen, when a tie on PushT turned
out to matter for `cem`.

## Validation tasks

Select your own models on validation tasks, never on seeds 100 to 102. The
validation tasks are not on the Hub. Make them as follows, then plan with
`planner=gd` on seeds 42 and 43.

PushT and Cube draw their tasks from the validation episodes, so a seed is all
they need:

```bash
# PushT; the filter rejects starts that are already at the goal
python projects/benchmark/plan.py --config-name=plan_mpc planner=gd seed=42 \
    env=pusht dataset=pusht objective=staged task_source=dset goal_H=25 \
    +min_start_measures.goal_distance=0 ckpt_path=<checkpoint>
# Cube; the cube must move at least 4 cm
python projects/benchmark/plan.py --config-name=plan_mpc planner=gd seed=42 \
    env=ogbench_cube_single dataset=ogbench_cube_single objective=all task_source=dset \
    goal_H=25 +min_start_measures.goal_distance=0.04 ckpt_path=<checkpoint>
```

The top-down mazes use the leveled task generator. It draws 500 tasks per level
and writes one 50-task file per seed, with seeds 42 and 43 beside the test seeds:

```bash
python -m jepa_agent.envs.pointmaze.leveled_tasks sample point_maze \
    hard=3.5:inf:2000000 --out <tasks> --dsets "$DATASET_DIR"
python -m jepa_agent.envs.pointmaze.leveled_tasks sample point_maze_medium \
    easy=2:3.5:3000000 medium=3.5:5:4000000 hard=5:inf:2000000 --out <tasks> --dsets "$DATASET_DIR"
# then: task_source=file task_spec_path=<tasks>/point_maze/hard/seeds/task_spec_s42.npz
```

With these bands and seed bases, the commands reproduce the test files as well.

Reacher draws random start and goal arm poses:

```bash
python -m jepa_agent.envs.dmc.reacher_tasks --out <tasks>/reacher --seeds 42 43
# then: task_source=file task_spec_path=<tasks>/reacher/task_spec_s42.npz
```

The first-person mazes convert the top-down files, one file at a time. A
first-person level uses the top-down level of the same name:

```bash
python -m jepa_agent.envs.pointmaze.ego_tasks point_maze_medium_ego \
    <tasks>/point_maze_medium/hard/seeds/task_spec_s42.npz \
    <tasks>/point_maze_medium_ego/hard/seeds/task_spec_s42.npz --level hard --seed 42
```

Rendering the goal frames needs a GL backend (`MUJOCO_GL=egl` on a GPU node).

## Running it

`ja bench expand` writes one suite spec per environment, task set, method and
planner, 210 in total. Each spec is named `v0.5-<env>-<tasks>-<method>-<planner>`.

```bash
source env.sh
bin/ja bench expand benchmarks/v0.5.yaml          # prints the spec paths
bin/ja bench run "$BENCH_DIR/specs/v0.5/v0.5-umaze-hard-svreg-cem.yaml"
bin/ja bench table "$BENCH_DIR/v0.5-umaze-hard-svreg-cem/<stamp>/manifest.json"
```

To run everything, loop over the specs:

```bash
for spec in $(bin/ja bench expand benchmarks/v0.5.yaml); do
  bin/ja bench run "$spec"
done
```

[docs/cluster.md](../../docs/cluster.md#benchmarks) explains what a run records.

## Results

Success rate (%) at the end of an executed block, as the mean ± sample SD over
the three task seeds, with 50 episodes per seed. Rows marked `(easy)` and
`(medium)` are the other two levels of the first-person Medium maze.

| Environment | Planner | `sg` | `sg_str` | `sigreg` | `svreg` | `slow_svreg` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `umaze` | gd | 24.0 ± 8.7 | 100.0 ± 0.0 | 98.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| `umaze` | cem | 24.0 ± 6.0 | 99.3 ± 1.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| `medmaze` | gd | 48.0 ± 6.0 | 70.0 ± 5.3 | 64.7 ± 16.0 | 94.7 ± 3.1 | 97.3 ± 1.1 |
| `medmaze` | cem | 49.3 ± 11.7 | 76.0 ± 7.2 | 72.7 ± 8.1 | 97.3 ± 3.1 | 92.7 ± 2.3 |
| `pusht` | gd | 70.0 ± 2.0 | 76.7 ± 4.6 | 67.3 ± 1.1 | 84.7 ± 12.1 | 92.0 ± 2.0 |
| `pusht` | cem | 90.0 ± 5.3 | 89.3 ± 2.3 | 71.3 ± 7.0 | 84.0 ± 5.3 | 90.7 ± 1.1 |
| `cube` | gd | 34.0 ± 8.0 | 47.3 ± 2.3 | 40.0 ± 6.0 | 67.3 ± 1.1 | 68.0 ± 7.2 |
| `cube` | cem | 46.7 ± 5.8 | 48.0 ± 5.3 | 47.3 ± 7.0 | 64.0 ± 8.0 | 75.3 ± 3.1 |
| `reacher` | gd | 38.7 ± 10.1 | 38.7 ± 3.1 | 49.3 ± 1.1 | 98.0 ± 0.0 | 100.0 ± 0.0 |
| `reacher` | cem | 38.7 ± 10.1 | 38.7 ± 4.6 | 53.3 ± 1.1 | 99.3 ± 1.1 | 100.0 ± 0.0 |
| `egoumaze-1traj` | gd | 8.0 ± 2.0 | 0.7 ± 1.1 | 1.3 ± 2.3 | 28.7 ± 4.2 | 83.3 ± 2.3 |
| `egoumaze-1traj` | cem | 4.7 ± 3.1 | 0.7 ± 1.1 | 0.7 ± 1.1 | 31.3 ± 6.1 | 88.0 ± 6.9 |
| `egoumaze-4traj` | gd | 20.0 ± 4.0 | 0.0 ± 0.0 | 2.7 ± 1.1 | 74.7 ± 3.1 | 100.0 ± 0.0 |
| `egoumaze-4traj` | cem | 16.0 ± 4.0 | 0.0 ± 0.0 | 1.3 ± 1.1 | 78.7 ± 5.8 | 98.7 ± 1.1 |
| `egoumaze-8traj` | gd | 9.3 ± 1.1 | 3.3 ± 2.3 | 2.7 ± 3.1 | 77.3 ± 1.1 | 100.0 ± 0.0 |
| `egoumaze-8traj` | cem | 5.3 ± 2.3 | 1.3 ± 2.3 | 2.0 ± 2.0 | 81.3 ± 3.1 | 98.7 ± 2.3 |
| `egoumaze-16traj` | gd | 3.3 ± 2.3 | 0.0 ± 0.0 | 6.7 ± 4.6 | 96.0 ± 3.5 | 100.0 ± 0.0 |
| `egoumaze-16traj` | cem | 2.7 ± 3.1 | 0.0 ± 0.0 | 3.3 ± 4.2 | 98.7 ± 1.1 | 100.0 ± 0.0 |
| `egomedmaze-1traj` | gd | 0.0 ± 0.0 | 1.3 ± 1.1 | 0.0 ± 0.0 | 54.7 ± 11.0 | 54.0 ± 7.2 |
| `egomedmaze-1traj` | cem | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 51.3 ± 8.3 | 63.3 ± 7.6 |
| `egomedmaze-4traj` | gd | 52.0 ± 13.1 | 44.7 ± 5.0 | 2.0 ± 2.0 | 62.0 ± 5.3 | 78.7 ± 4.2 |
| `egomedmaze-4traj` | cem | 54.7 ± 8.3 | 45.3 ± 5.0 | 0.7 ± 1.1 | 61.3 ± 3.1 | 82.0 ± 9.2 |
| `egomedmaze-8traj` | gd | 46.7 ± 3.1 | 35.3 ± 1.1 | 1.3 ± 1.1 | 69.3 ± 4.6 | 88.7 ± 5.8 |
| `egomedmaze-8traj` | cem | 46.0 ± 2.0 | 38.0 ± 2.0 | 0.0 ± 0.0 | 68.0 ± 6.0 | 86.0 ± 5.3 |
| `egomedmaze-16traj` | gd | 11.3 ± 2.3 | 33.3 ± 1.1 | 2.7 ± 2.3 | 76.7 ± 7.6 | 84.7 ± 3.1 |
| `egomedmaze-16traj` | cem | 9.3 ± 6.1 | 38.0 ± 4.0 | 0.0 ± 0.0 | 64.0 ± 9.2 | 83.3 ± 1.1 |
| `egomedmaze-1traj (easy)` | gd | 2.7 ± 3.1 | 14.7 ± 1.1 | 13.3 ± 4.2 | 71.3 ± 7.0 | 86.7 ± 5.0 |
| `egomedmaze-1traj (easy)` | cem | 4.0 ± 2.0 | 17.3 ± 3.1 | 16.0 ± 6.9 | 75.3 ± 5.0 | 94.0 ± 4.0 |
| `egomedmaze-1traj (medium)` | gd | 0.0 ± 0.0 | 6.0 ± 0.0 | 2.7 ± 1.1 | 62.0 ± 12.2 | 74.7 ± 8.1 |
| `egomedmaze-1traj (medium)` | cem | 0.0 ± 0.0 | 7.3 ± 6.1 | 0.0 ± 0.0 | 66.0 ± 10.6 | 80.7 ± 4.2 |
| `egomedmaze-4traj (easy)` | gd | 89.3 ± 7.6 | 88.0 ± 2.0 | 40.0 ± 8.0 | 86.7 ± 6.1 | 97.3 ± 1.1 |
| `egomedmaze-4traj (easy)` | cem | 89.3 ± 8.1 | 91.3 ± 1.1 | 43.3 ± 10.1 | 83.3 ± 2.3 | 96.0 ± 2.0 |
| `egomedmaze-4traj (medium)` | gd | 79.3 ± 1.1 | 69.3 ± 4.2 | 10.0 ± 6.0 | 79.3 ± 6.1 | 91.3 ± 1.1 |
| `egomedmaze-4traj (medium)` | cem | 76.0 ± 2.0 | 76.0 ± 11.1 | 11.3 ± 4.2 | 77.3 ± 3.1 | 85.3 ± 4.2 |
| `egomedmaze-8traj (easy)` | gd | 86.0 ± 4.0 | 95.3 ± 1.1 | 39.3 ± 9.9 | 89.3 ± 3.1 | 94.7 ± 3.1 |
| `egomedmaze-8traj (easy)` | cem | 93.3 ± 3.1 | 96.0 ± 3.5 | 41.3 ± 8.1 | 84.7 ± 1.1 | 90.7 ± 2.3 |
| `egomedmaze-8traj (medium)` | gd | 70.7 ± 5.0 | 71.3 ± 3.1 | 7.3 ± 4.6 | 77.3 ± 1.1 | 86.7 ± 6.1 |
| `egomedmaze-8traj (medium)` | cem | 68.7 ± 9.0 | 70.0 ± 2.0 | 5.3 ± 4.2 | 74.7 ± 3.1 | 87.3 ± 4.6 |
| `egomedmaze-16traj (easy)` | gd | 87.3 ± 2.3 | 84.0 ± 2.0 | 26.0 ± 6.9 | 92.0 ± 2.0 | 99.3 ± 1.1 |
| `egomedmaze-16traj (easy)` | cem | 84.0 ± 3.5 | 88.0 ± 2.0 | 28.7 ± 8.1 | 86.0 ± 2.0 | 98.0 ± 0.0 |
| `egomedmaze-16traj (medium)` | gd | 48.7 ± 4.2 | 66.7 ± 6.1 | 12.0 ± 2.0 | 82.7 ± 3.1 | 93.3 ± 3.1 |
| `egomedmaze-16traj (medium)` | cem | 45.3 ± 3.1 | 70.0 ± 7.2 | 8.0 ± 2.0 | 80.7 ± 8.1 | 92.0 ± 3.5 |

## Selected models

Each cell gives the encoder learning rate, then the regularizer weight where the
method has one. One model per cell was selected from a sweep of 4 learning rates
and 3 weights.

| Environment | `sg` | `sg_str` | `sigreg` | `svreg` | `slow_svreg` |
| --- | --- | --- | --- | --- | --- |
| `umaze` | 1e-5 | 1e-3, 1e-2 | 1e-4, 0.1 | 1e-4, 10 | 1e-4, 10 |
| `medmaze` | 1e-6 | 1e-4, 1e-1 | 1e-4, 0.05 | 1e-3, 100 | 1e-3, 100 |
| `pusht` | 1e-5 | 1e-5, 1e-3 | 1e-6, 0.01 | 1e-4, 10 | 1e-4, 100 |
| `cube` | 1e-5 | 1e-5, 1e-2 | 1e-4, 0.05 | 1e-4, 10 | 1e-4, 30 |
| `reacher` | 1e-4 | 1e-4, 1e-2 | 1e-3, 0.01 | 1e-3, 100 | 1e-4, 10 |
| `egoumaze-1traj` | 1e-3 | 1e-4, 1e-1 | 1e-3, 0.05 | 1e-3, 10 | 1e-3, 30 |
| `egoumaze-4traj` | 1e-4 | 1e-3, 1e-2 | 1e-3, 0.01 | 1e-3, 10 | 1e-3, 30 |
| `egoumaze-8traj` | 1e-3 | 1e-3, 1e-2 | 1e-3, 0.1 | 1e-3, 10 | 1e-3, 10 |
| `egoumaze-16traj` | 1e-3 | 1e-3, 1e-2 | 1e-5, 0.01 | 1e-3, 10 | 1e-3, 10 |
| `egomedmaze-1traj` | 1e-6 | 1e-4, 1e-2 | 1e-4, 0.1 | 1e-3, 10 | 1e-3, 10 |
| `egomedmaze-4traj` | 1e-4 | 1e-4, 1e-3 | 1e-3, 0.05 | 1e-3, 30 | 1e-4, 10 |
| `egomedmaze-8traj` | 1e-4 | 1e-4, 1e-2 | 1e-3, 0.05 | 1e-3, 10 | 1e-3, 30 |
| `egomedmaze-16traj` | 1e-4 | 1e-4, 1e-2 | 1e-3, 0.1 | 1e-3, 30 | 1e-4, 10 |

All models train at batch size 64 with actions normalized by the training split's
statistics. The training entry point and the sweep configs are not in the
repository yet.
