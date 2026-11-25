# OGBench (point mazes and cube-single)

The OGBench env covers two [OGBench](https://github.com/seohongpark/ogbench)
families on `mujoco>=3.2`, the goal-reaching point mazes (`locomaze`) and the
single-cube tabletop task (`manipspace`), behind the env class
`jepa_agent.envs.ogbench.OGBenchAgentEnv`. The mazes match the mmbench2
collections and the cube matches LeWM's `cube_single_expert` collection.

The simulator is built on first use, so you can build the env and score
stored states on nodes without a GL backend. Stepping and rendering need one,
`MUJOCO_GL=egl` on GPU nodes or `osmesa` on a headless CPU node, as
[the envs design page](../design/envs.md) describes.

## Interface

| | |
|---|---|
| registry names | `ogbench_point_arena`, `ogbench_point_maze` (OGBench's `pointmaze-medium-v0`), `ogbench_point_bottleneck`, `ogbench_point_circle`, `ogbench_point_spiral`; `ogbench_cube_single` (`cube-single-v0`) |
| requires | `jepa-agent[envs-ogbench]` to step or render the sim |
| state | point mazes: 9-dim `[xy, vel, goal, xy − goal, ‖xy − goal‖] / 20`, mmbench2's stored observation, where `vel` is the last env step's displacement. Cube: `qpos(21) ‖ qvel(20)`, 41 dims, the raw sim state, with the block position at `qpos[14:17]` |
| action | point mazes: 2-D force in [−1, 1], applied for `action_repeat=4` env steps per wrapper step, the cadence of the mmbench2 collections. Cube: 5-D (Δxyz, Δyaw, gripper), one env step per frame |
| observation | `visual` uint8 HWC at `image_size` (default 224). Point mazes render from OGBench's default camera. Cube renders from OGBench's `front_pixels` camera with the gripper recoloured to the purple of OGBench's pixel tasks, which matches LeWM's frames to a mean absolute pixel difference below 1. `proprio`: a `zeros(1)` placeholder for the mazes, which have none in OGBench, so models ablate it; for cube, the arm's 19-dim proprioception vector |
| constructor knobs | `task`, `image_size`, `action_repeat` (default: the task's), `max_episode_steps` |
| per-episode `reset` params | none |
| dataset | one LeRobot v3.0 dataset per split; see Dataset |
| vectorization | no gymnasium vector surface, so `SyncVectorAgentEnv` only |

## Simulation

`arena` and `medium` are OGBench's own maps, while `bottleneck`, `circle` and
`spiral` come from mmbench2 (Nicklas Hansen, MIT) and are built on OGBench's
maze env. The ids register with mmbench2's 400-step budget, and the env's
`max_episode_steps`, 1000 by default, overrides it for evaluation.

Restoring a state works differently for each family.

- The point maze places the agent and the goal marker from the state vector,
  with the velocity set to zero. Mid-episode states therefore replay from
  rest, an approximation that ManiSkill shares.
- The cube writes the joint positions and velocities straight back, which is
  exact. Recorded episodes replay bitwise-close, with a qpos error of about
  1e-5 over 30 steps.

## Success criterion

```
point mazes:  ‖xy(cur) − xy(goal)‖ ≤ 1.0 raw maze units   (agent position of the current vs the goal state; OGBench's goal tolerance)
cube:         ‖block(cur) − block(goal)‖ ≤ 0.04 m   (qpos[14:17] of the current and the goal state; OGBench's tolerance)
```

`metrics` reports `state_dist` for the mazes, in raw units, and `block_dist`
for the cube, in metres.

These thresholds are science constants, because planning success rates are
comparable across runs only while they stay fixed.
`tests/envs/test_ogbench.py::TestSuccessCriterion` pins them, and
`tests/envs/test_ogbench_collections.py` checks them against the collections
when `OGBENCH_COLLECTIONS` and `OGBENCH_CUBE_H5` point at the data. Change a
threshold and its tests together, with a CHANGELOG entry.

### Maze verdict

The maze verdict compares the agent's position with the agent position in the
goal state, so it follows whatever goal the planner was shown. Under
`task_source: dset` that is the sub-goal `goal_H` steps ahead, and under
`dset_final` it is the episode's last frame.

OGBench's native criterion is the distance to the maze's own goal marker. The
two criteria agree whenever the goal state sits on the marker, which holds for
the evaluations run here, expert `dset_final` and `random_state`. Under
`dset`, or `dset_final` on non-expert splits, they can disagree, and the goal
state decides. The marker in the rendered goal frame stays wherever the
episode placed it. It is visual only, since the planner works in latent
space.

Expert episodes end on the marker. When they are graded against the marker as
the goal (`goal_from_init`), final-state success is 0.99-1.00 and
initial-state success is 0.00 on all five collections.

### Cube verdict

The cube verdict compares against the block pose of the goal state, so the
goal must come from data. `task_source: dset_final` uses the episode's own end
state, while the LeWM preset under Usage uses `dset` with a goal 25 steps
ahead and deliberately includes stationary pairs. There is no random task
distribution, and `sample_random_goal_state` raises.

The tolerance is LeWM's own, and the criterion reproduces the file's `success`
flag on 99.95% of rows. The collection test asserts at least 99% on a
2,000-row sample.

## Measures

`measure(state, goal)` reports the quantity that each criterion thresholds,
for use in task filters and diagnostics.

- For the point mazes, `goal_distance` is the agent's straight-line distance
  to the goal state's agent position, in raw units.
- For the cube, `goal_distance` is the block's distance to the goal block
  position, in metres. `arm_distance` is the distance of the arm and gripper
  joints to the goal's, so a segment in which only the arm moves reads as arm
  motion without block motion.

With the `dset` task source, you can set
`min_start_measures: {goal_distance: 0.04}` to keep only cube segments whose
block has to move by the success tolerance, although the LeWM preset leaves
the filters empty.

## Dataset

The point-maze datasets are converted from the mmbench2 regimes. The cube
dataset comes from LeWM's `cube_single_expert.h5` on Hugging Face
(`quentinll/lewm-cube`, 10k episodes × 201 frames).

To convert the cube file, install the `train` and `data-lewm` extras and
convert directly from the HDF5 file. The conversion does not write out the
raw collection, which would take about 300 GB.

```bash
uv sync --extra train --extra data-lewm
bin/ja data convert ogbench-cube \
  --src /data/cube_single_expert.h5 --out /data/cube-v3 --workers 8
```

`--n-episodes N` converts a leading subset, and `--val-fraction` defaults to
0.1. `--split-seed` defaults to 42 and fixes the permutation of episodes
between the splits. Video is encoded losslessly, and the converter checks
every frame. `--chunk-cap-mb` sets the size of the packed video files, 195 MiB
by default.

`train/` and `val/` are separate complete datasets that keep the source
episode IDs. The last action of each episode is NaN in the source, and it
becomes zero in the converted data.

## Usage

### Training on cube

Compose `train` with `env=ogbench_cube_single`,
`dataset=ogbench_cube_single` and `dataset.data_path=/data/cube-v3` in the
normal training entry point, in place of the config's default path
`$DATASET_DIR/cube_single_expert`. Pass the parent directory, not `train/` or
`val/`. The loader uses the written splits and normalizes both with the train
split's statistics (`docs/design/datasets.md`, "Dataset configs").

### Planning on cube

Run the packaged `plan_ogbench_cube_lewm` config through any planning entry
point. Planning steps the sim, so you need the `envs-ogbench` extra as well.

```bash
python projects/temporal-straightening/plan.py \
    --config-path=pkg://jepa_agent.configs --config-name=plan_ogbench_cube_lewm \
    ckpt_path=<run>/checkpoints/model_latest.pt dataset.data_path=/data/cube-v3
```

The config samples the held-out `val/` trajectories with `task_source=dset`,
with the goal 25 env steps ahead and stationary pairs included. It uses
frameskip 5 and two plans that execute 25 steps each, and it checks success
at every env step at the native 4 cm tolerance. CEM uses 300 samples, top 30,
30 iterations and a horizon of 25 env steps, and the run uses seed 42 with 50
evaluations.

`dset` draws segments without replacement, so no two of the 50 tasks share
a segment, though one episode can give several.

LeWM draws its evaluation start and goal pairs from its whole training file,
`cube_single_expert`, of which it trains on 90%, so most of its goals come
from training trajectories. This config uses held-out `val/` trajectories
only.
