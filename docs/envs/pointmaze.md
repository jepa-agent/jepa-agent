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
