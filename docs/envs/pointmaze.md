# Point maze

For first-person observations and driving controls, see [Egocentric PointMaze](pointmaze_egocentric.md).

The point maze is D4RL's maze2d task, a point mass on slide joints that moves
through a walled maze under 2-D motor torques. The env class is
`jepa_agent.envs.pointmaze.PointMazeAgentEnv`, and it runs on `mujoco>=3.2`
with the physics constants of the environment the lab's datasets came from.

Eval frames match the dataset pixels, because planning evals feed env renders
to an encoder trained on dataset frames. The env renders with
`mujoco.Renderer` but keeps the offscreen-camera convention of mujoco_py, and
the remaining per-frame MSE of about 25/255² comes from edge antialiasing
only. The default MuJoCo free camera (1.5× distance, upright orientation)
costs point-maze planning about 40 or more success points, and Simulation
gives the camera settings that avoid this loss.

## Interface

| | |
|---|---|
| registry names | `point_maze` (U-maze), `point_maze_medium` |
| state | `[x, y, vel_x, vel_y]` (qpos ‖ qvel) |
| action | 2-D motor torque in [−1, 1] |
| observation | `visual` uint8 HWC at `render_size` (default 224); `proprio` = state. Rendering needs a GL backend, `MUJOCO_GL=osmesa` on a headless host |
| constructor knobs | `maze`: a preset (u_maze, medium and large, each with an `_eval` variant, plus small and open) or a raw maze-spec string; `density_scale` and `damping_scale`, applied when the MJCF is built; `with_target` (default false) appends the target position to the state; `task_velocity` (`random`, the default, or `zero`) sets whether random start and goal states carry a velocity; `render_size`; `reward_type`, `reset_target` |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 collection (tables and video) with variable-length episodes |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

The `point_maze` and `point_maze_medium` config groups set `maze`,
`reward_type`, `reset_target`, `density_scale` and `damping_scale`.
`with_target` and `render_size` keep their constructor defaults unless you
pass them.

## Simulation

The physics constants match the environment the lab's datasets were collected
in, with a timestep of 0.01, a `frame_skip` of 5, a motor gear of 100 and
velocities clipped to ±5.

`qpos` is relative to the particle body origin at world (1.2, 1.2). Maze cell
`(w, h)` has its world center at `(w + 1, h + 1)`, which is qpos
`(w − 0.2, h − 0.2)`.

The camera is a free camera that looks at the median static-geom position from
distance `stat.extent`, with azimuth 90 and elevation −90, and its images
keep the bottom-up orientation of `sim.render` in mujoco_py.

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 0.5 maze units   (half a cell)
```

Success means the point reached the goal cell, to within half a cell of the
maze grid. Velocities do not count toward success, but they do count in
`metrics["state_dist"]`. Goal states sampled by the wrapper carry random
velocities, so `state_dist` at success is typically far above 0.5.

The threshold is a science constant, because planning success rates are
comparable across runs and with the papers only while it stays fixed.
`tests/envs/test_pointmaze.py::TestSuccessCriterion` pins it, so change the
threshold and the test together, with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports two distances in maze units, for use in task
filters and diagnostics.

- `goal_distance` is the geodesic, the shortest path around the walls, which
  is a straight line when the goal is in view. Where two wall cells touch only
  at a corner, the geodesic goes around the corner rather than through it.
- `straight_distance` is the straight-line distance, which understates the
  geodesic whenever a wall lies between the two points.

`goal_distance` is a measure, not the success test. Success stays the
straight-line test, so near a wall corner a success can sit slightly more than
0.5 from its goal along the maze.

With the `dset` task source, `min_start_measures: {goal_distance: d}` keeps
only segments whose start lies at least `d` along the maze from its goal.

## Leveled evaluation tasks

The leveled tasks are fixed start and goal sets for the U-maze and Medium
mazes, grouped by how far the goal is along the maze. They replace the
dataset-segment protocol as the headline point-maze evaluation, because that
protocol asks too little of a planner. The sets live on the Hub as
`agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval`, one folder per
env and level.

The evaluation files are `seeds/task_spec_s<seed>.npz`, 50 tasks
each: seeds 100, 101 and 102 are the test draws and 42 and 43 the validation
draws for choosing hyperparameters. `task_spec.npz` holds all 500 sampled tasks,
the five draws first; it is the pool the draws come from, not an evaluation
set, since a run over it would score the validation rows too. `tasks.json`
lists every task's seed, distances, bends and scripted steps.
`task_source=file` loads any file, by local path or as
`hf://agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval@<revision>/<env>/<level>/<file>`
(the published sets are revision `1d975e7febd96e15aaf46beb71f331c1688d4f05`),
and `python -m jepa_agent.envs.pointmaze.leveled_tasks` regenerates them. The evaluation
protocol and results are on the temporal-straightening reproduction page.

### The dataset-segment protocol

DINO-WM's protocol (`task_source=dset`, `goal_H=25`) takes a start and a goal
from one dataset trajectory, 25 env steps apart. The data is random-action
exploration, so 25 steps rarely move the point far. The median start-to-goal
distance is 1.3 cells on Medium and 1.7 on U-maze, and 16% of the Medium tasks
start inside the success radius. A Medium score is higher than a U-maze score
under this protocol because the tasks are shorter, not because the maze is
easier, and a planner that reaches a goal one cell away is not tested on
corners at all.

### Levels

A level is a band of geodesic distance, the shortest path around the walls in
maze cells, over the env's own random start and goal distribution (the
`random_state` sampler). A position is uniform over the free space, 0.1 maze
units from the walls, and start and goal are at rest. The band edges are the same for both mazes, because a
planner's reach is set by cells and corners rather than by the size of the
maze. Medium has three levels, easy, medium and hard. The U-maze has two: the
longest task in its hard set is 4.6 cells, short of the 5-cell edge, so its
hard level is everything from 3.5 cells up and covers the band that Medium
calls medium.

The two upper Medium levels were named hard and long until the task set's
revision `7ec6f3f763df76538455d138a2572e06c6874870`; that revision still loads
under the old folder names, and the task files are the same.

| maze | level | geodesic (cells) | share of random pairs | median geodesic | mean bends | controller reached | scripted steps (median) |
|---|---|---|---|---|---|---|---|
| U-maze | easy | 2 to 3.5 | 39% | 2.6 | 1.1 | 99% | 13 |
| U-maze | hard | 3.5 and up | 7% | 3.8 | 1.9 | 100% | 21 |
| Medium | easy | 2 to 3.5 | 27% | 2.8 | 1.0 | 98% | 14 |
| Medium | medium | 3.5 to 5 | 30% | 4.3 | 1.7 | 96% | 21 |
| Medium | hard | 5 and up | 21% | 5.7 | 2.3 | 96% | 29 |

Bends count the corners of the shortest path. Scripted steps are the env
steps a heuristic controller needs to reach the goal, driving at the velocity
cap along that path and braking into the goal. The column before it is the
share of tasks the controller reached within 400 steps, and the median is over
those. A U-maze hard task is tip to tip: both ends sit in the outer halves of
the two arms.

Each level holds 500 tasks. The generator rejects a draw whose start or goal
lies within 0.02 maze units, in position and velocity, of a state of the
training data; in the published sets the nearest such state is 0.020 away.

### Examples

The frames below are the env's own 224 px observations. Green is the start,
red the goal (shown here only; the goal frame the planner sees has no marker),
and yellow the geodesic. Each row shows the 10th, 50th and 90th percentile of
the level by distance.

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

Starts (green) and goals (red) of the three test draws, 150 tasks per level,
on the maze grid in the frames' orientation. Positions are uniform over the
free space 0.1 maze units from the walls; the U-maze hard level is tip to tip,
and the Medium hard level leaves the central cells almost empty.

| U-maze easy | U-maze hard |
|---|---|
| ![U-maze easy, test starts and goals](../assets/pointmaze/point_maze_easy_tasks.png) | ![U-maze hard, test starts and goals](../assets/pointmaze/point_maze_hard_tasks.png) |

| Medium easy | Medium medium | Medium hard |
|---|---|---|
| ![Medium easy, test starts and goals](../assets/pointmaze/point_maze_medium_easy_tasks.png) | ![Medium medium, test starts and goals](../assets/pointmaze/point_maze_medium_medium_tasks.png) | ![Medium hard, test starts and goals](../assets/pointmaze/point_maze_medium_hard_tasks.png) |
