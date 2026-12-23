# Point maze

The point maze is D4RL's maze2d task, a point mass that moves through a walled
maze under 2-D motor torques. This page covers the top-down view, and
[Egocentric PointMaze](pointmaze_egocentric.md) the first-person one. The env
class is `jepa_agent.envs.pointmaze.PointMazeAgentEnv`, and it runs on
`mujoco>=3.2`.

![Four training episodes in the U-maze.](../assets/data/point_maze.webp)

*Four training episodes in the U-maze.*

![Four training episodes in the Medium maze.](../assets/data/point_maze_medium.webp)

*Four training episodes in the Medium maze.*

## Interface

| | |
|---|---|
| registry names | `point_maze` (U-maze), `point_maze_medium` |
| state | `[x, y, vel_x, vel_y]` (qpos ‖ qvel) |
| action | 2-D motor torque in [−1, 1] |
| observation | `visual` uint8 HWC at `render_size` (default 224); `proprio` = state. Rendering needs a GL backend, `MUJOCO_GL=osmesa` on a headless host |
| constructor knobs | `maze`, a preset (`u_maze`, `medium` and `large`, each with an `_eval` variant, plus `small` and `open`) or a raw maze-spec string; `density_scale` and `damping_scale`; `with_target` (default false) appends the target position to the state; `task_velocity` (`random`, the default, or `zero`) gives random start and goal states a random velocity or none; `render_size`; `reward_type`; `reset_target` |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 collection (tables and video) with variable-length episodes |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

## Simulation

The physics matches the lab's dataset collections: a timestep of 0.01, a
`frame_skip` of 5, a motor gear of 100 and velocities clipped to ±5. Maze cell
`(w, h)` has its center at qpos `(w − 0.2, h − 0.2)`.

The camera looks straight down and keeps mujoco_py's bottom-up orientation, so
env renders match the dataset frames up to edge antialiasing. Keep it: MuJoCo's
default free camera costs point-maze planning 40 or more success points.

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 0.5 maze units   (half a cell)
```

Velocities count in `metrics["state_dist"]` but not toward success. Random
goal states carry random velocities, so `state_dist` at success is often far
above 0.5. The threshold is a science constant, pinned by
`tests/envs/test_pointmaze.py::TestSuccessCriterion`.

## Measures

`measure(state, goal)` reports two distances in maze units, for task filters
and diagnostics.

```
goal_distance      = geodesic(cur[:2], goal[:2])   (the shortest path around the walls)
straight_distance  = ‖goal[:2] − cur[:2]‖
```

With `task_source=dset`, `min_start_measures: {goal_distance: d}` keeps only
segments whose start lies at least `d` from the goal along the maze.

## Goals

The leveled task sets are the headline point-maze evaluation, because
DINO-WM's dataset-segment tasks ask too little of a planner.

### Dataset-segment tasks

DINO-WM's protocol (`task_source=dset`, `goal_H=25`) takes a start and a goal
25 env steps apart on one dataset trajectory. The data is random-action
exploration, so the median start-to-goal distance is only 1.3 cells on Medium
and 1.7 on U-maze, and 16% of the Medium tasks start inside the success radius.
Medium scores higher than U-maze under this protocol because its tasks are
shorter.

### Leveled tasks

The leveled tasks are fixed start and goal sets for the U-maze and Medium,
grouped by how far the goal is along the maze. They are on the Hub in
`jepa-agent/ja-benchmark`, revision `f558e617132187e77db30bcd7129562dd1680371`, as
`umaze/leveled_eval/<level>/` and `medmaze/leveled_eval/<level>/`.

- `seeds/task_spec_s<seed>.npz` holds 50 tasks. Seeds 100, 101 and 102 are the
  test draws. The validation draws for choosing hyperparameters, seeds 42 and
  43, have no files of their own on the Hub;
  [Benchmark v0](../../projects/ja-benchmark-v0/README.md#validation-tasks)
  gives the commands that make them.
- `task_spec.npz` holds all 500 sampled tasks, the five draws first. It is the
  pool, not an evaluation set, because it includes the validation rows.
- `tasks.json` lists each task's seed, distances, bends and scripted steps.

Load a file with `task_source=file` and `task_spec_path`, as a local path or as
`hf://jepa-agent/ja-benchmark@<revision>/<umaze|medmaze>/leveled_eval/<level>/<file>`.
The evaluation protocol and results are on the
[temporal-straightening reproduction page](../../projects/temporal-straightening/reproduction.md).

### Levels

A level is a band of geodesic distance in maze cells, over the env's own random
start and goal distribution (`random_state`). Both mazes use the same band
edges. `python -m jepa_agent.envs.pointmaze.leveled_tasks sample` fills each
level with 500 tasks.

```text
# sketch of sample() in jepa_agent/envs/pointmaze/leveled_tasks.py, for one level [lo, hi)
seed = the level's seed base
while len(tasks) < 500:
    # both uniform over the free space, 0.1 from the walls, at rest
    start = env.sample_random_start_state(seed)
    goal = env.sample_random_goal_state(seed, start)
    near = start or goal within 0.02 of a training-data state   # position and velocity
    if lo <= env.measure(start, goal)["goal_distance"] < hi and not near:
        tasks.append((start, goal))                    # with its bends and scripted steps
    seed += 1
```

Medium has three levels: easy, medium and hard. The U-maze has two, because the
longest task in its hard set is 4.6 cells, short of the 5-cell edge.

| maze | level | geodesic (cells) | share of random pairs | median geodesic | mean bends | controller reached | scripted steps (median) |
|---|---|---|---|---|---|---|---|
| U-maze | easy | 2 to 3.5 | 39% | 2.6 | 1.1 | 99% | 13 |
| U-maze | hard | 3.5 and up | 7% | 3.8 | 1.9 | 100% | 21 |
| Medium | easy | 2 to 3.5 | 27% | 2.8 | 1.0 | 98% | 14 |
| Medium | medium | 3.5 to 5 | 30% | 4.3 | 1.7 | 96% | 21 |
| Medium | hard | 5 and up | 21% | 5.7 | 2.3 | 96% | 29 |

Bends count the corners of the shortest path. Scripted steps are the env steps
a heuristic controller needs, driving at the velocity cap along that path and
braking into the goal. "Controller reached" is the share of tasks it reached
within 400 steps, and the median is over those.

### Examples

The frames are the env's own 224 px observations, with the start in green, the
goal in red and the geodesic in yellow. The planner's goal frame has no marker.
Each row shows the 10th, 50th and 90th percentile of the level by distance.

**U-maze easy**

| 2.1 cells, in view | 2.6 cells, 1 bend | 3.2 cells, 2 bends |
|---|---|---|
| ![U-maze easy, 2.1 cells, in view](../assets/pointmaze/point_maze_easy_0.png) | ![U-maze easy, 2.6 cells, 1 bend](../assets/pointmaze/point_maze_easy_1.png) | ![U-maze easy, 3.2 cells, 2 bends](../assets/pointmaze/point_maze_easy_2.png) |

**U-maze hard**

| 3.6 cells, 2 bends | 3.8 cells, 2 bends | 4.4 cells, 2 bends |
|---|---|---|
| ![U-maze hard, 3.6 cells, 2 bends](../assets/pointmaze/point_maze_hard_0.png) | ![U-maze hard, 3.8 cells, 2 bends](../assets/pointmaze/point_maze_hard_1.png) | ![U-maze hard, 4.4 cells, 2 bends](../assets/pointmaze/point_maze_hard_2.png) |

**Medium easy**

| 2.2 cells, in view | 2.8 cells, 2 bends | 3.4 cells, 1 bend |
|---|---|---|
| ![Medium easy, 2.2 cells, in view](../assets/pointmaze/point_maze_medium_easy_0.png) | ![Medium easy, 2.8 cells, 2 bends](../assets/pointmaze/point_maze_medium_easy_1.png) | ![Medium easy, 3.4 cells, 1 bend](../assets/pointmaze/point_maze_medium_easy_2.png) |

**Medium medium**

| 3.7 cells, 2 bends | 4.3 cells, 3 bends | 4.9 cells, 1 bend |
|---|---|---|
| ![Medium medium, 3.7 cells, 2 bends](../assets/pointmaze/point_maze_medium_medium_0.png) | ![Medium medium, 4.3 cells, 3 bends](../assets/pointmaze/point_maze_medium_medium_1.png) | ![Medium medium, 4.9 cells, 1 bend](../assets/pointmaze/point_maze_medium_medium_2.png) |

**Medium hard**

| 5.1 cells, 1 bend | 5.7 cells, 2 bends | 6.8 cells, 2 bends |
|---|---|---|
| ![Medium hard, 5.1 cells, 1 bend](../assets/pointmaze/point_maze_medium_hard_0.png) | ![Medium hard, 5.7 cells, 2 bends](../assets/pointmaze/point_maze_medium_hard_1.png) | ![Medium hard, 6.8 cells, 2 bends](../assets/pointmaze/point_maze_medium_hard_2.png) |

**Test draws on the maze**

These maps show the starts and goals of the three test draws, 150 tasks per
level. The U-maze hard level runs tip to tip, and the Medium hard level leaves
the central cells almost empty.

| U-maze easy | U-maze hard |
|---|---|
| ![U-maze easy, test starts and goals](../assets/pointmaze/point_maze_easy_tasks.png) | ![U-maze hard, test starts and goals](../assets/pointmaze/point_maze_hard_tasks.png) |

| Medium easy | Medium medium | Medium hard |
|---|---|---|
| ![Medium easy, test starts and goals](../assets/pointmaze/point_maze_medium_easy_tasks.png) | ![Medium medium, test starts and goals](../assets/pointmaze/point_maze_medium_medium_tasks.png) | ![Medium hard, test starts and goals](../assets/pointmaze/point_maze_medium_hard_tasks.png) |
