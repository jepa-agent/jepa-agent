# Benchmark v0.5

Benchmark v0.5 compares five ways of training a JEPA world model on the same
planning tasks. Every model has a ResNet encoder trained from scratch on pixels,
with a single latent token of width 384, and is evaluated by closed-loop
planning. The checkpoints and the task files are pinned on the Hub, and
`benchmarks/v0.5.yaml` lists every suite, so each number can be rerun with
`ja bench`.

The Hub repos are private for now: the models are `jepa-agent/v0.5-<env>-<method>`
and the task files are in the dataset `jepa-agent/ja_benchmark`.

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

Each environment is evaluated on its hardest task set.

| Name in suites | Environment | Tasks | Planner action bounds |
| --- | --- | --- | --- |
| `umaze` | PointMaze UMaze | `hard` leveled goals | none |
| `medmaze` | PointMaze Medium | `hard` leveled goals | none |
| `pusht` | PushT | `seg25`: goals 25 steps ahead in validation episodes | none |
| `cube` | OGBench Cube | `seg25`: goals 25 steps ahead, cube moves at least 4 cm | none |
| `reacher` | DM Control Reacher | `hard` leveled goals | ±1 |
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

Seeds 100 to 102 are the test tasks. The hyperparameters below were selected on
seeds 42 and 43 with the `gd` planner.

## Running it

`ja bench expand` writes one suite spec per environment, method and planner, 130
in total. Each spec is named `v0.5-<env>-<tasks>-<method>-<planner>`.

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

## Selected models

Each cell gives the encoder learning rate, then the regularizer weight where the
method has one. One model per cell was selected from a sweep of 4 learning rates
and 3 weights.

| Environment | `sg` | `sg_str` | `sigreg` | `svreg` | `slow_svreg` |
| --- | --- | --- | --- | --- | --- |
| `umaze` | 1e-5 | 1e-3, 1e-2 | 1e-4, 0.1 | 1e-4, 10 | 1e-4, 10 |
| `medmaze` | 1e-6 | 1e-4, 1e-1 | 1e-4, 0.05 | 1e-3, 30 | 1e-3, 30 |
| `pusht` | 1e-5 | 1e-5, 1e-3 | 1e-6, 0.01 | 1e-4, 10 | 1e-4, 10 |
| `cube` | 1e-4 | 1e-5, 1e-2 | 1e-3, 0.05 | 1e-3, 10 | 1e-3, 30 |
| `reacher` | 1e-4 | 1e-4, 1e-3 | 1e-3, 0.01 | 1e-3, 10 | 1e-3, 100 |
| `egoumaze-1traj` | 1e-3 | 1e-4, 1e-1 | 1e-3, 0.05 | 1e-3, 10 | 1e-3, 30 |
| `egoumaze-4traj` | 1e-4 | 1e-4, 1e-2 | 1e-3, 0.01 | 1e-3, 10 | 1e-3, 30 |
| `egoumaze-8traj` | 1e-3 | 1e-3, 1e-2 | 1e-3, 0.05 | 1e-3, 10 | 1e-3, 10 |
| `egoumaze-16traj` | 1e-3 | 1e-3, 1e-2 | 1e-5, 0.01 | 1e-3, 10 | 1e-3, 10 |
| `egomedmaze-1traj` | 1e-6 | 1e-4, 1e-2 | 1e-4, 0.05 | 1e-3, 10 | 1e-3, 10 |
| `egomedmaze-4traj` | 1e-4 | 1e-4, 1e-3 | 1e-3, 0.05 | 1e-3, 30 | 1e-3, 30 |
| `egomedmaze-8traj` | 1e-4 | 1e-4, 1e-3 | 1e-3, 0.05 | 1e-3, 10 | 1e-4, 10 |
| `egomedmaze-16traj` | 1e-4 | 1e-4, 1e-2 | 1e-5, 0.01 | 1e-3, 30 | 1e-4, 10 |

All models train at batch size 64 with actions normalized by the training split's
statistics. The training entry point and the sweep configs are not in the
repository yet.
