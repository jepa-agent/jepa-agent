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
| dataset | `jepa_agent.data.envs.ogbench` over the collection layout ([data/collection.py](../../src/jepa_agent/data/collection.py)): point mazes converted from the mmbench2 regimes by `data.envs.ogbench_convert`; cube from LeWM's `cube_single_expert.h5` (Hugging Face `quentinll/lewm-cube`, 10k × 201 frames) by `data.envs.ogbench_cube_convert` (`data-lewm` extra; ~300 GB uncompressed, so convert in a job) |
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
point mazes:  ‖xy − goal‖ ≤ 1.0 raw maze units      (the state's own dist × 20; OGBench's goal tolerance)
cube:         ‖block(cur) − block(goal)‖ ≤ 0.04 m   (qpos[14:17] of the current and the goal state; OGBench's tolerance)
```

- The maze verdict reads the goal carried *in the state* — the env's own task —
  and ignores the `task` argument, as the design allows for envs whose sim
  computes the verdict. Under `task_source: dset` (a `goal_H`-ahead sub-goal)
  success therefore means reaching the maze goal while `metrics["state_dist"]`
  is measured to the sub-goal frame; `task_source: dset_final` (the episode's
  last frame as the goal) makes the two coincide, and expert episodes end in
  success (final-state success 0.99–1.00, initial 0.00 on all five collections).
- The cube is judged against the goal state's block pose, so the goal must
  come from data: use `task_source: dset_final`, whose goal is the episode's
  own end state (the block has to move; under `dset` the block is often still
  at rest 25 frames in and the task is trivially solved). There is no random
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
