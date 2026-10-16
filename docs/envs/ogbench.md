# OGBench (point mazes and cube-single)

Two [OGBench](https://github.com/seohongpark/ogbench) families behind
`jepa_agent.envs.ogbench.OGBenchAgentEnv`: the goal-reaching point mazes
(`locomaze`) and the single-cube tabletop task (`manipspace`), on `mujoco>=3.2`.
Everything that differs between the families — building the sim, the state
layout, restore, the success criterion, proprioception, the camera — lives on
an `OGBenchTask` (`envs/ogbench/state.py`), so the wrapper never branches on
which env it is. The sim is constructed lazily on first use and `evaluate` is
pure, so the wrapper can be built and stored states scored on nodes without a
GL backend; stepping and rendering need one (`MUJOCO_GL=egl` on GPU nodes,
`osmesa` headless on CPU — [docs/design/envs.md](../design/envs.md)).

| | |
|---|---|
| registry names | `ogbench_point_arena`, `ogbench_point_maze` (OGBench's `pointmaze-medium-v0`), `ogbench_point_bottleneck`, `ogbench_point_circle`, `ogbench_point_spiral`; `ogbench_cube_single` (`cube-single-v0`) |
| state | point mazes: 9-dim `[xy, vel, goal, xy − goal, ‖xy − goal‖] / 20` — mmbench2's stored observation (`vel` is the last env step's displacement); cube: `qpos(21) ‖ qvel(20)`, 41 dims, the raw sim state (`qpos[14:17]` is the block position) |
| action | point mazes: 2-D force in [−1, 1], each wrapper step applies it for `action_repeat=4` env steps (the mmbench2 collections' cadence); cube: 5-D (Δxyz, Δyaw, gripper), one env step per frame |
| observation | `visual` uint8 HWC at `image_size` (default 224): point mazes from OGBench's default camera; cube from OGBench's `front_pixels` camera with the gripper recoloured to OGBench's pixel-task purple — how LeWM's `cube_single_expert` collection was rendered (mean abs pixel difference < 1 against it). `proprio`: zeros(1) placeholder for the mazes (OGBench mazes have none; models ablate it), the arm's 19-dim `compute_ob_info` vector for cube (`CUBE_PROPRIO_KEYS` order) |
| knobs (constructor kwargs) | `task`, `image_size`, `action_repeat` (default: the task's), `max_episode_steps` |
| per-episode `reset` params | none |
| dataset | `jepa_agent.data.envs.ogbench` over the collection loader ([data/collection.py](../../src/jepa_agent/data/collection.py), one LeRobot v3.0 dataset per split): point mazes converted from the mmbench2 regimes by `data.envs.ogbench_convert`; cube from LeWM's `cube_single_expert.h5` (Hugging Face `quentinll/lewm-cube`, 10k × 201 frames) by the `ogbench-cube` kind of `python -m jepa_agent.data.lerobot convert` (`data-lewm` extra; below) |
| vectorization | no gymnasium vector surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

Maze provenance: `arena` and `medium` are OGBench's own maps; `bottleneck`,
`circle` and `spiral` are mmbench2's (Nicklas Hansen, MIT), built in
`envs/ogbench/tasks.py` as a subclass of OGBench's `MazeEnv` over a map table
and a task-cell table — OGBench hardcodes its maps inside `__init__`, so the
subclass re-does that one step and inherits walls, reset, step and rendering.
The ids register with mmbench2's 400-step budget; the wrapper's
`max_episode_steps` (default 1000) overrides it for evaluation.

State restore (`reset`): the point maze places the agent and the goal marker
from the state vector with the velocity zeroed (mid-episode states replay from
rest, an approximation shared with ManiSkill); the cube writes `qpos`/`qvel`
straight back with `set_state`, which is exact — recorded episodes replay
bitwise-close (qpos error ~1e-5 over 30 steps).

## Success criteria

```
point mazes:  ‖xy(cur) − xy(goal)‖ ≤ 1.0 raw maze units   (agent position of the current vs the goal state; OGBench's goal tolerance)
cube:         ‖block(cur) − block(goal)‖ ≤ 0.04 m   (qpos[14:17] of the current and the goal state; OGBench's tolerance)
```

- The maze verdict is judged against the *bound goal state's* agent position,
  so it follows whatever goal the planner was shown: the `goal_H`-ahead
  sub-goal under `task_source: dset`, the episode's last frame under
  `dset_final`. OGBench's native criterion — distance to the maze's own marker,
  the state's `dist` entry — coincides with it whenever the goal state sits on
  the marker, which holds for the evaluations run here (expert `dset_final`,
  `random_state`); under `dset`, or `dset_final` on non-expert splits, the two
  can disagree and the bound goal wins. The marker in the rendered goal frame
  stays wherever the episode placed it — visual only, the planner works in
  latent space. Expert episodes end on the marker: graded against the marker as
  the goal (`goal_from_init`), final-state success is 0.99–1.00 and initial-state
  success 0.00 on all five collections.
- The cube is judged against the goal state's block pose, so the goal must
  come from data. `task_source: dset_final` uses the episode's own end state;
  the LeWM preset below uses `dset` with a goal 25 steps ahead, deliberately
  including stationary pairs. There is no random
  task distribution: `sample_random_goal_state` raises. The tolerance is LeWM's
  own — the criterion reproduces the file's `success` flag on 99.95% of rows.
- `metrics`: `state_dist` (mazes, raw units) and `block_dist` (cube, metres).

These constants are science constants; planning success rates are only
comparable across runs if they never drift. They are pinned by
`tests/envs/test_ogbench.py::TestSuccessCriterion`, and checked against the
collections (expert final states, LeWM's success flag, restore + replay + frame
parity) by `tests/envs/test_ogbench_collections.py` when `OGBENCH_COLLECTIONS`
(and `OGBENCH_CUBE_H5`) point at the data. Change either only together, with a
CHANGELOG entry.

## Measures

`measure(state, goal)` reports what each criterion thresholds. The point mazes'
`goal_distance` is the agent's straight-line distance to the goal state's agent
position in raw units. The cube's is the block's distance to the goal block
position in metres, with `arm_distance`, the arm and gripper joints' distance
to the goal's (`qpos[:14]`), beside it, so a segment in which only the arm
moves reads as arm motion without block motion; with the `dset` task source,
`min_start_measures: {goal_distance: 0.04}` keeps only segments whose block has
to move by the success tolerance.

## Cube through LeRobot v3

Install the existing `train` and `data-lewm` extras, then convert directly from
LeWM's HDF5 file without materializing the ~300 GB raw collection:

```bash
uv sync --extra train --extra data-lewm
uv run python -m jepa_agent.data.lerobot convert ogbench-cube \
  --src /data/cube_single_expert.h5 --out /data/cube-v3 --workers 8
```

`--n-episodes N` converts a leading subset. `--val-fraction` defaults to 0.1;
`--split-seed` defaults to 42 (a fixed permutation of the file's episodes).
Each worker reads one episode, encodes `libx264rgb -qp 0`, and verifies every
frame. Episodes are joined into video files packed up to `--chunk-cap-mb`
(default 195 MiB; the mp4 kind shares the option) with a hard 200 MiB check on
the joined file, and into data parquet files packed up to 95 MiB with a 100 MiB
check. The source SHA256 is streamed
once into the root manifest. `train/` and `val/` are separate complete datasets;
the sidecars retain source episode IDs and the 41 state / 19 proprio columns
have names. The terminal NaN action becomes zero and remains a valid row,
matching the collection convention; frames beyond available actions are invalid.

For training, compose `train` with `env=ogbench_cube_single`,
`dataset=ogbench_cube_single`, and `dataset.data_path=/data/cube-v3` in the
normal training entry point (the config's default is
`$DATASET_DIR/cube_single_expert`). Pass the parent directory, not `train/` or
`val/`. The loader uses the written splits and computes shared normalization
over train then val.

For planning, run the packaged `plan_ogbench_cube_lewm` config through any
planning entry point:

```bash
python projects/temporal-straightening/plan.py \
    --config-path=pkg://jepa_agent.configs --config-name=plan_ogbench_cube_lewm \
    ckpt_path=<run>/checkpoints/model_latest.pt dataset.data_path=/data/cube-v3
```

It samples the held-out
`val/` trajectories with `task_source=dset`: goal 25 env steps ahead, stationary
pairs included, frameskip 5, two plans executing 25 steps each, success checked
every env step at the native 4 cm tolerance. CEM uses 300 samples, top 30,
30 iterations, and a 25-env-step horizon; seed 42 and 50 evaluations.

One deliberate difference: LeWM draws its evaluation start/goal pairs from
its whole training file (`cube_single_expert`, of which it trains on 90%), so
most of its goals come from training trajectories. This config uses held-out
`val/` trajectories only.

Main has no `min_goal_displacement` or `episode_balanced` config keys: empty
measure filters include stationary pairs, and `dset` draws distinct episodes
uniformly without replacement (not a guaranteed balanced allocation). The branch's
`ogbench_replay` task source, external validation-file list/hashes, and
`save_task_success` switch are not ported. This evaluates the converted expert
hold-out, not PR #63's separate validation corpus.
