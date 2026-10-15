# Point maze

A point mass on slide joints moves through a walled maze, as in D4RL's maze2d.
It is driven by 2-D motor torques and runs on `mujoco>=3.2`. The env class is
`jepa_agent.envs.pointmaze.PointMazeAgentEnv`.

| | |
|---|---|
| registry names | `point_maze` (U-maze), `point_maze_medium` |
| state | `[x, y, vel_x, vel_y]` (qpos ‖ qvel) |
| action | 2-D motor torque in [−1, 1] |
| observation | `visual` uint8 HWC (`render_size`, default 224; needs a GL backend — `MUJOCO_GL=osmesa` headless), `proprio` = state |
| knobs (constructor kwargs) | `maze` (presets: u_maze/medium/large + `_eval` variants, or a raw maze-spec string), `density_scale`, `damping_scale` (applied at MJCF build time) |
| per-episode `reset` params | none |
| dataset | `jepa_agent.data.envs.point_maze` — variable-length tensor episodes, padding-aware stats |
| vectorization | no gymnasium surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 0.5 maze units   (half a cell)
```

- Success means the point reached the goal cell. The threshold is half a cell
  of the maze grid.
- Success ignores velocities, but they inflate `metrics["state_dist"]`. Goal
  states sampled by the wrapper carry random velocities, so `state_dist` at
  success is typically far above 0.5.

The threshold is a science constant. Planning success rates are comparable
across runs, and with the papers, only while it stays fixed.
`tests/envs/test_pointmaze.py::TestSuccessCriterion` pins it. Change the
threshold and the test together, with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports two distances.

- `goal_distance` is the geodesic, the shortest path around the walls. It is
  a straight line when the goal is in view. It comes from a visibility graph
  over the wall-cell corners, built once per maze. A point where two wall
  cells touch only at a corner has no width, so the geodesic goes around it.
- `straight_distance` is the straight line. It understates the geodesic
  whenever a wall lies between the two points.

`goal_distance` is a measure, not the success test. Success stays the
straight-line test, so near a wall corner a success can sit slightly more than
0.5 from its goal along the maze. A position inside a wall raises a
`ValueError`.

With the `dset` task source, `min_start_measures: {goal_distance: d}` keeps
only segments whose start lies at least `d` along the maze from its goal.

## Notes

- `qpos` is **relative to the particle body origin at world (1.2, 1.2)**. Maze
  cell `(w, h)` has its world center at `(w + 1, h + 1)`, which is qpos
  `(w − 0.2, h − 0.2)`.
- The physics constants match the environment the lab's datasets were
  collected in. They are timestep 0.01, frame_skip 5, gear 100 and velocity
  clip ±5.
- The env renders with `mujoco.Renderer` and keeps mujoco_py's
  offscreen-camera convention, so eval frames match the dataset pixels. The
  per-frame MSE is about 25/255², from edge antialiasing only. The camera is a
  free camera with lookat at the median static-geom position, distance
  `stat.extent`, azimuth 90 and elevation −90. Images have the bottom-up
  orientation of `mujoco_py`'s `sim.render`.
- Planning evals feed env renders to an encoder trained on dataset frames, so
  the renders must match. The default free camera (1.5× distance, upright
  orientation) costs point-maze planning about 40 or more success points.
