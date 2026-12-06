# OGBench (point mazes and cube-single)

The OGBench env covers two [OGBench](https://github.com/seohongpark/ogbench)
families on `mujoco>=3.2`: the goal-reaching point mazes (`locomaze`) and the
single-cube tabletop task (`manipspace`). The env class is
`jepa_agent.envs.ogbench.OGBenchAgentEnv`. The mazes match the mmbench2
collections, and the cube matches LeWM's `cube_single_expert` collection.

The simulator is built on first use, so you can build the env and score stored
states without a GL backend. Stepping and rendering need one, as
[the envs design page](../design/envs.md) describes.

## Interface

| | |
|---|---|
| registry names | `ogbench_point_arena`, `ogbench_point_maze` (OGBench's `pointmaze-medium-v0`), `ogbench_point_bottleneck`, `ogbench_point_circle`, `ogbench_point_spiral`; `ogbench_cube_single` (`cube-single-v0`) |
| requires | `jepa-agent[envs-ogbench]` to step or render the sim |
| state | point mazes: 9-D `[xy, vel, goal, xy − goal, ‖xy − goal‖] / 20`, mmbench2's stored observation, where `vel` is the last env step's displacement. Cube: 41-D `qpos(21) ‖ qvel(20)`, with the block position at `qpos[14:17]` |
| action | point mazes: 2-D force in [−1, 1], repeated for `action_repeat=4` env steps, the cadence of the mmbench2 collections. Cube: 5-D (Δxyz, Δyaw, gripper), one env step per frame |
| observation | `visual` uint8 HWC at `image_size` (default 224). Mazes render from OGBench's default camera. Cube renders from the `front_pixels` camera with the gripper recoloured purple to match LeWM's frames. `proprio`: a `zeros(1)` placeholder for the mazes, which have no proprioception; the arm's 19-D vector for cube |
| constructor knobs | `task`, `image_size`, `action_repeat` (default: the task's), `max_episode_steps` (default 1000) |
| per-episode `reset` params | none |
| dataset | one LeRobot v3.0 dataset per split; see [Dataset](#dataset) |
| vectorization | no gymnasium vector surface, so `SyncVectorAgentEnv` only |

## Simulation

`arena` and `medium` are OGBench's own maps. `bottleneck`, `circle` and
`spiral` come from mmbench2 (Nicklas Hansen, MIT) and are built on OGBench's
maze env. The ids register with mmbench2's 400-step budget, and the env's
`max_episode_steps` overrides it for evaluation.

Restoring a state works differently for each family.

```python
# OGBenchAgentEnv.reset in jepa_agent/envs/ogbench/wrapper.py, then the task's restore
self.env.reset(seed=int(seed))
# point mazes (PointMazeTask.restore): the state is stored divided by OBS_SCALE = 20
raw = state * OBS_SCALE
base.set_goal(goal_xy=self._xy(raw, "goal"))                   # the goal marker
base.set_state(self._xy(raw, "xy"), np.zeros(base.model.nv))   # the agent, at rest
# cube (CubeTask.restore)
base.set_state(state[lay["qpos"]], state[lay["qvel"]])
```

The point maze drops the velocity, so mid-episode states replay from rest. The
cube's restore is exact, and recorded episodes replay with a qpos error of
about 1e-5 over 30 steps.

## Success criterion

```
point mazes:  ‖xy(cur) − xy(goal)‖ ≤ 1.0 raw maze units   (OGBench's goal tolerance)
cube:         ‖block(cur) − block(goal)‖ ≤ 0.04 m         (qpos[14:17]; OGBench's tolerance)
```

`metrics` reports `state_dist` for the mazes, in raw units, and `block_dist`
for the cube, in metres.

The thresholds are science constants, pinned by
`tests/envs/test_ogbench.py::TestSuccessCriterion`.
`tests/envs/test_ogbench_collections.py` also checks them against the data when
`OGBENCH_COLLECTIONS` and `OGBENCH_CUBE_H5` point at it. Change a threshold and
its tests together, with a CHANGELOG entry.

### Maze verdict

The maze verdict compares the agent with the agent position in the goal state,
so it follows whatever goal the planner was shown. Under `task_source: dset`
that is the sub-goal `goal_H` steps ahead, and under `dset_final` it is the
episode's last frame.

OGBench's own criterion is the distance to the maze's goal marker. The two
agree when the goal state sits on the marker, as in the evaluations run here,
expert `dset_final` and `random_state`. Under `dset`, or `dset_final` on
non-expert splits, they can disagree, and the goal state decides. The marker in
the rendered goal frame stays where the episode placed it. On all five
collections, expert episodes graded against the marker reach 0.99-1.00 success
at the final state and 0.00 at the initial state.

### Cube verdict

The cube verdict compares against the goal state's block position, so the goal
must come from data. `task_source: dset_final` uses the episode's own end
state, and the LeWM preset under [Usage](#usage) uses `dset` with a goal 25
steps ahead. There is no random task distribution, and
`sample_random_goal_state` raises.

The tolerance is LeWM's own, and the criterion reproduces the file's `success`
flag on 99.95% of rows.

## Measures

`measure(state, goal)` reports the quantity that each criterion thresholds, for
task filters and diagnostics.

```
point mazes:  goal_distance = ‖xy(cur) − xy(goal)‖                 raw maze units
cube:         goal_distance = ‖block(cur) − block(goal)‖           metres, qpos[14:17]
              arm_distance  = ‖qpos(cur)[:14] − qpos(goal)[:14]‖   arm and gripper joints
```

`arm_distance` shows a segment in which only the arm moves as arm motion
without block motion.

With `task_source=dset`, `min_start_measures: {goal_distance: 0.04}` keeps only
cube segments whose block has to move by the success tolerance. The LeWM preset
leaves the filters empty.

## Dataset

The point-maze datasets are converted from the mmbench2 regimes. The cube
dataset comes from LeWM's `cube_single_expert.h5` on Hugging Face
(`quentinll/lewm-cube`, 10k episodes × 201 frames).

To convert the cube file, install the `train` and `data-lewm` extras and
convert straight from the HDF5 file. This skips the raw collection, which would
take about 300 GB.

```bash
uv sync --extra train --extra data-lewm
bin/ja data convert ogbench-cube \
  --src /data/cube_single_expert.h5 --out /data/cube-v3 --workers 8
```

- `--n-episodes N` converts a leading subset.
- `--val-fraction` defaults to 0.1, and `--split-seed` (default 42) fixes which
  episodes go to each split.
- `--chunk-cap-mb` sets the size of the packed video files, 195 MiB by default.

Video is encoded losslessly, and the converter checks every frame. `train/` and
`val/` are separate complete datasets that keep the source episode IDs. The
last action of each episode is NaN in the source and zero in the converted
data.

## Usage

### Training on cube

Compose `train` with `env=ogbench_cube_single`, `dataset=ogbench_cube_single`
and `dataset.data_path=/data/cube-v3`, which replaces the default
`$DATASET_DIR/cube_single_expert`. Pass the parent directory, not `train/` or
`val/`. The loader normalizes both splits with the train split's statistics.

### Planning on cube

Run the packaged `plan_ogbench_cube_lewm` config through any planning entry
point. Planning steps the sim, so it also needs the `envs-ogbench` extra.

```bash
python projects/temporal-straightening/plan.py \
    --config-path=pkg://jepa_agent.configs --config-name=plan_ogbench_cube_lewm \
    ckpt_path=<run>/checkpoints/model_latest.pt dataset.data_path=/data/cube-v3
```

The config takes 50 tasks from the held-out `val/` trajectories with
`task_source=dset`, goals 25 env steps ahead and stationary pairs included. No
two tasks share a segment. It plans at frameskip 5 with two plans of 25
executed steps each, and checks success at every env step. CEM uses 300
samples, top 30, 30 iterations and a horizon of 25 env steps, with seed 42.

LeWM draws its evaluation pairs from its whole training file, of which it
trains on 90%, so most of its goals come from training trajectories. This
config uses held-out trajectories only.
