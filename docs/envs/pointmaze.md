# Point maze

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
| constructor knobs | `maze`: a preset (u_maze, medium and large, each with an `_eval` variant, plus small and open) or a raw maze-spec string; `density_scale` and `damping_scale`, applied when the MJCF is built; `with_target` (default false) appends the target position to the state; `render_size`; `reward_type`, `reset_target` |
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
`agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval`, and
`scripts/pointmaze_leveled_tasks.py` regenerates them.

### The dataset-segment protocol

DINO-WM's protocol (`task_source=dset`, `goal_H=25`) takes a start and a goal
from one dataset trajectory, 25 env steps apart. The data is random-action
exploration, so 25 steps rarely move the point far. The median start-to-goal
distance is 1.3 cells on Medium and 1.7 on U-maze, and 16% of the Medium tasks
start inside the success radius. The Medium number is higher than the U-maze
number because the tasks are shorter, not because the maze is easier. Under
MPC, the straightening reproduction's DINO channel baseline scores 93% on the
U-maze tasks and 97% on Medium, and its straightened arm 100% and 99%, so the
protocol cannot tell the two apart.

### Levels

A level is a band of geodesic distance, the shortest path around the walls in
maze cells, over the env's own random start and goal distribution (the
`random_state` sampler). The bands are the same for both mazes, because a
planner's reach is set by cells and corners rather than by the size of the
maze. The U-maze has no long level: its longest path, tip to tip, is 4.6 cells.

| maze | level | geodesic (cells) | share of random pairs | median geodesic | mean bends | scripted steps (median) |
|---|---|---|---|---|---|---|
| U-maze | easy | 2 to 3.5 | 33% | 2.5 | 1.2 | 15 |
| U-maze | hard | 3.5 and up | 5% | 3.8 | 1.9 | 22 |
| Medium | easy | 2 to 3.5 | 29% | 2.8 | 1.0 | 15 |
| Medium | hard | 3.5 to 5 | 30% | 4.2 | 1.7 | 23 |
| Medium | long | 5 and up | 24% | 5.8 | 2.4 | 30 |

Bends count the corners of the shortest path. Scripted steps are the env
steps a controller that drives at the velocity cap along that path needs to
reach the goal, so they are close to a lower bound on the episode length. A
U-maze hard task is tip to tip: both ends sit in the outer halves of the two
arms. Each level holds 500 tasks, and no start or goal lies within 0.025 maze
units of a training-data state in position and velocity.

The frames below are the env's own 224 px observations. Green is the start,
red the goal (shown here only; the goal frame the planner sees has no marker),
and yellow the geodesic. Each row shows the 10th, 50th and 90th percentile of
the level by distance.

**U-maze easy**

| 2.1 cells, 1 bend | 2.5 cells, in view | 3.3 cells, 2 bends |
|---|---|---|
| ![U-maze easy, 2.1 cells](../assets/pointmaze/point_maze_easy_0.png){ width=200 } | ![U-maze easy, 2.5 cells](../assets/pointmaze/point_maze_easy_1.png){ width=200 } | ![U-maze easy, 3.3 cells](../assets/pointmaze/point_maze_easy_2.png){ width=200 } |

**U-maze hard**

| 3.6 cells, 1 bend | 3.8 cells, 2 bends | 4.3 cells, 2 bends |
|---|---|---|
| ![U-maze hard, 3.6 cells](../assets/pointmaze/point_maze_hard_0.png){ width=200 } | ![U-maze hard, 3.8 cells](../assets/pointmaze/point_maze_hard_1.png){ width=200 } | ![U-maze hard, 4.3 cells](../assets/pointmaze/point_maze_hard_2.png){ width=200 } |

**Medium easy**

| 2.2 cells, 1 bend | 2.8 cells, 1 bend | 3.4 cells, 1 bend |
|---|---|---|
| ![Medium easy, 2.2 cells](../assets/pointmaze/point_maze_medium_easy_0.png){ width=200 } | ![Medium easy, 2.8 cells](../assets/pointmaze/point_maze_medium_easy_1.png){ width=200 } | ![Medium easy, 3.4 cells](../assets/pointmaze/point_maze_medium_easy_2.png){ width=200 } |

**Medium hard**

| 3.6 cells, 2 bends | 4.2 cells, 3 bends | 4.8 cells, 2 bends |
|---|---|---|
| ![Medium hard, 3.6 cells](../assets/pointmaze/point_maze_medium_hard_0.png){ width=200 } | ![Medium hard, 4.2 cells](../assets/pointmaze/point_maze_medium_hard_1.png){ width=200 } | ![Medium hard, 4.8 cells](../assets/pointmaze/point_maze_medium_hard_2.png){ width=200 } |

**Medium long**

| 5.1 cells, 1 bend | 5.8 cells, 2 bends | 6.7 cells, 3 bends |
|---|---|---|
| ![Medium long, 5.1 cells](../assets/pointmaze/point_maze_medium_long_0.png){ width=200 } | ![Medium long, 5.8 cells](../assets/pointmaze/point_maze_medium_long_1.png){ width=200 } | ![Medium long, 6.7 cells](../assets/pointmaze/point_maze_medium_long_2.png){ width=200 } |

### Protocol

A result is the mean over three test draws of 50 tasks, the per-seed files
`seeds/task_spec_gH<H>_s<seed>.npz` for seeds 100, 101 and 102. Seeds 42 and
43 are validation draws for choosing hyperparameters such as the
straightening weight. The goal the planner sees is the env's frame at the goal
state, and success is the env's rule, the point within half a cell of the goal.
Open-loop planning on the easy level keeps the 25-step horizon of the
dataset-segment protocol. On the hard and long levels it plans and executes 50
steps, because a scripted controller already needs 22 to 30 steps there; use
the `gH50` files for those runs. MPC keeps its 20 replans of 5 steps on every
level.

To run one cell, pass the task file to the planning entry point:

```bash
python projects/temporal-straightening/plan.py --config-name=plan_gd \
    env=point_maze dataset=point_maze ckpt_path=<checkpoint> \
    task_source=file n_evals=50 seed=100 \
    task_spec_path=hf://agentic-learning-ai-lab/jepa-agent-pointmaze-leveled-eval/point_maze/hard/seeds/task_spec_gH50_s100.npz \
    goal_H=50 planner.horizon_env_steps=50 agent.n_taken_env_steps=50
```

Drop the three horizon overrides and use a `gH25` file for the easy level or
for MPC (`--config-name=plan_mpc`). A file path works in place of the Hub
path. `tasks.json` next to each `task_spec.npz` lists every task's seed,
geodesic and straight-line distance, bends and scripted steps.

### Reference results

MPC success (%) of the temporal-straightening reproduction's Table 1
checkpoints, mean over the three test draws, baseline / straightened. The
straightening weight of the global encoders is chosen on the validation draws
(DINO global 0.1 on both mazes, ResNet global 0.1 on U-maze and 0.001 on
Medium); the spatial encoders use the paper's 0.1.

| encoder | U-maze easy | U-maze hard | Medium easy | Medium hard | Medium long |
|---|---|---|---|---|---|
| DINO channel (14×14×8) | 59 / 96 | 34 / 85 | 57 / 70 | 30 / 40 | 7 / 16 |
| DINO global (1×384) | 33 / 90 | 11 / 97 | 34 / 70 | 17 / 45 | 9 / 15 |
| ResNet spatial (14×14×8) | 39 / 100 | 20 / 99 | 35 / 91 | 17 / 73 | 8 / 56 |
| ResNet global (1×384) | 39 / 69 | 31 / 19 | 45 / 52 | 19 / 27 | 9 / 13 |

The same DINO channel pair scores 93 / 100 on U-maze and 97 / 99 on Medium
under the dataset-segment protocol. Open-loop planning is lower everywhere.
For DINO channel it is 25 / 54 on U-maze easy, 8 / 30 on U-maze hard, 28 / 26
on Medium easy and 12 / 5 on Medium hard. The standard deviation over the
three draws is about 5 points, so differences under 10 points within a column
are noise.
