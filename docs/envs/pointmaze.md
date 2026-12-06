# Point maze

The point maze is D4RL's maze2d task, a point mass that moves through a walled
maze under 2-D motor torques. This page covers the top-down view, and
[Egocentric PointMaze](pointmaze_egocentric.md) covers the first-person camera
and driving controls. The env class is
`jepa_agent.envs.pointmaze.PointMazeAgentEnv`, and it runs on `mujoco>=3.2`.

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

The physics constants match the environment the lab's datasets were collected
in: a timestep of 0.01, a `frame_skip` of 5, a motor gear of 100 and
velocities clipped to ±5.

`qpos` is relative to the particle body at world (1.2, 1.2), so maze cell
`(w, h)` has its center at qpos `(w − 0.2, h − 0.2)`.

The camera looks straight down at the median static-geom position from
distance `stat.extent`, and its images keep mujoco_py's bottom-up orientation.
Env renders then match the dataset frames that the encoder was trained on, up
to edge antialiasing. Keep this camera: MuJoCo's default free camera costs
point-maze planning 40 or more success points.

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 0.5 maze units   (half a cell)
```

Velocities do not count toward success, but they do count in
`metrics["state_dist"]`. Random goal states carry random velocities, so
`state_dist` at success is often far above 0.5.

The threshold is a science constant, pinned by
`tests/envs/test_pointmaze.py::TestSuccessCriterion`. Change the two together,
with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports two distances in maze units, for task filters
and diagnostics.

```
goal_distance      = geodesic(cur[:2], goal[:2])   (the shortest path around the walls)
straight_distance  = ‖goal[:2] − cur[:2]‖
```

Where two wall cells touch only at a corner, the geodesic goes around the
corner. Success uses the straight line, so near a wall corner a success can sit
slightly more than 0.5 from its goal along the maze. With `task_source=dset`,
`min_start_measures: {goal_distance: d}` keeps only segments whose start lies
at least `d` from the goal along the maze.

## Goals

The leveled task sets are the headline point-maze evaluation. DINO-WM's
dataset-segment tasks are still available, but they ask too little of a
planner.

### Dataset-segment tasks

DINO-WM's protocol (`task_source=dset`, `goal_H=25`) takes a start and a goal
25 env steps apart on one dataset trajectory. The data is random-action
exploration, so the point rarely moves far in 25 steps. The median
start-to-goal distance is 1.3 cells on Medium and 1.7 on U-maze, and 16% of
the Medium tasks start inside the success radius. Medium scores higher than
U-maze under this protocol because its tasks are shorter, and a planner that
reaches goals one cell away is never tested on corners.

### Leveled tasks

The leveled tasks are fixed start and goal sets for the U-maze and Medium,
grouped by how far the goal is along the maze. They are on the Hub as
`agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval`, revision
`1d975e7febd96e15aaf46beb71f331c1688d4f05`, with one folder per env and level.
Each folder holds these files.

- `seeds/task_spec_s<seed>.npz` holds 50 tasks. Seeds 100, 101 and 102 are the
  test draws, and 42 and 43 are validation draws for choosing hyperparameters.
- `task_spec.npz` holds all 500 sampled tasks, the five draws first. It is the
  pool the draws come from, not an evaluation set, because a run over it also
  scores the validation rows.
- `tasks.json` lists each task's seed, distances, bends and scripted steps.

Load a file with `task_source=file` and `task_spec_path`, as a local path or as
`hf://agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval@<revision>/<env>/<level>/<file>`.
`scripts/pointmaze_leveled_tasks.py` regenerates the sets. The evaluation
protocol and results are on the
[temporal-straightening reproduction page](../../projects/temporal-straightening/reproduction.md).

### Levels

A level is a band of geodesic distance in maze cells, over the env's own random
start and goal distribution (`random_state`). Both mazes use the same band
edges, because a planner's reach depends on cells and corners rather than on
the size of the maze. `scripts/pointmaze_leveled_tasks.py sample` fills each
level with 500 tasks.

```text
# sketch of sample() in scripts/pointmaze_leveled_tasks.py, for one level [lo, hi)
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
longest task in its hard set is 4.6 cells, short of the 5-cell edge. Its hard
level is everything from 3.5 cells up, the band Medium calls medium.

| maze | level | geodesic (cells) | share of random pairs | median geodesic | mean bends | controller reached | scripted steps (median) |
|---|---|---|---|---|---|---|---|
| U-maze | easy | 2 to 3.5 | 39% | 2.6 | 1.1 | 99% | 13 |
| U-maze | hard | 3.5 and up | 7% | 3.8 | 1.9 | 100% | 21 |
| Medium | easy | 2 to 3.5 | 27% | 2.8 | 1.0 | 98% | 14 |
| Medium | medium | 3.5 to 5 | 30% | 4.3 | 1.7 | 96% | 21 |
| Medium | hard | 5 and up | 21% | 5.7 | 2.3 | 96% | 29 |

Bends count the corners of the shortest path. Scripted steps are the env steps
a heuristic controller needs to reach the goal, driving at the velocity cap
along that path and braking into the goal. "Controller reached" is the share of
tasks it reached within 400 steps, and the median is over those. A U-maze hard
task runs tip to tip, with both ends in the outer halves of the two arms.

In the published sets, the nearest training-data state to any start or goal is
0.020 away.

### Examples

The frames below are the env's own 224 px observations. Green is the start,
red the goal and yellow the geodesic. The planner's goal frame has no marker.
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

These maps show the starts (green) and goals (red) of the three test draws,
150 tasks per level, in the frames' orientation. The U-maze hard level runs tip
to tip, and the Medium hard level leaves the central cells almost empty.

| U-maze easy | U-maze hard |
|---|---|
| ![U-maze easy, test starts and goals](../assets/pointmaze/point_maze_easy_tasks.png) | ![U-maze hard, test starts and goals](../assets/pointmaze/point_maze_hard_tasks.png) |

| Medium easy | Medium medium | Medium hard |
|---|---|---|
| ![Medium easy, test starts and goals](../assets/pointmaze/point_maze_medium_easy_tasks.png) | ![Medium medium, test starts and goals](../assets/pointmaze/point_maze_medium_medium_tasks.png) | ![Medium hard, test starts and goals](../assets/pointmaze/point_maze_medium_hard_tasks.png) |
