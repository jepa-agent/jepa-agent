# Benchmark v0

Benchmark v0 compares five ways of training a JEPA world model on the same
planning tasks. Every model has a ResNet encoder trained from scratch on pixels,
with a single latent token of width 384, and is evaluated by closed-loop
planning. The checkpoints and the task files are pinned on the Hub, and
`projects/ja-benchmark-v0/suites` lists every suite, so each number can
be rerun with `ja bench`.

The models are in the model zoo, `jepa-agent/model-zoo`, under
`<env>/<method>/ja-v0` (`ja-v0-<n>traj` for the first-person mazes, by the
number of training trajectories), and the task files are in the dataset
`jepa-agent/ja-benchmark`.

The benchmark is numbered apart from the package. v0 is preliminary: v0.1,
v0.2 and so on follow until v1.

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

Each maze is evaluated on its hardest level. The first-person mazes are also
evaluated on their easier levels (`easy` for UMaze, `easy` and `medium` for
Medium), with the models selected on `hard`.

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
python projects/ja-benchmark-v0/plan.py --config-name=plan_mpc planner=gd seed=42 \
    env=pusht dataset=pusht objective=staged task_source=dset goal_H=25 \
    +min_start_measures.goal_distance=0 ckpt_path=<checkpoint>
# Cube; the cube must move at least 4 cm
python projects/ja-benchmark-v0/plan.py --config-name=plan_mpc planner=gd seed=42 \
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

The suites are defined in `suites/`: `common.yaml` holds the shared protocol and
each other file one environment, or the four trajectory counts of a
first-person maze. `ja bench expand` writes one suite spec per
environment, task set, method and planner, 250 in total. Each spec is named `v0-<env>-<tasks>-<method>-<planner>`.

```bash
source env.sh
bin/ja bench expand projects/ja-benchmark-v0/suites          # prints the spec paths
bin/ja bench run "$BENCH_DIR/specs/v0/v0-umaze-hard-svreg-cem.yaml"
bin/ja bench table "$BENCH_DIR/v0-umaze-hard-svreg-cem/<stamp>/manifest.json"
```

To run everything, loop over the specs:

```bash
for spec in $(bin/ja bench expand projects/ja-benchmark-v0/suites); do
  bin/ja bench run "$spec"
done
```

[docs/cluster.md](../../docs/cluster.md#benchmarks) explains what a run records.

## Results

For the success rates, see the charts in the
[benchmarks section](https://jepa-agent.org/#benchmarks) of the landing page
(`landing/index.html` in this repository). They cover the two top-down mazes,
the two first-person mazes with one training trajectory (every goal level),
PushT, Cube and Reacher, under both planners. The full result tables will be published with
the formal release. Until then, `ja bench table` prints the numbers of a run
from its manifest.

One model per environment and method was selected from a sweep of 4 learning
rates and 3 weights.

All models train at batch size 64 with actions normalized by the training split's
statistics. The training entry point and the sweep configs are not in the
repository yet.
