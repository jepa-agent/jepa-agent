# Point maze

A point mass on slide joints in a walled maze (D4RL's maze2d), driven by 2-D
motor torques on `mujoco>=3.2`
(`jepa_agent.envs.pointmaze.PointMazeAgentEnv`). Physics constants (timestep
0.01, frame_skip 5, gear 100, velocity clip ±5) match the environment the
lab's datasets were collected in. Rendering moved from mujoco_py to
`mujoco.Renderer` but keeps mujoco_py's offscreen-camera convention so eval
frames match the dataset pixels (per-frame MSE ~25/255², edge antialiasing
only): free camera with lookat = median static-geom position, distance =
`stat.extent`, azimuth 90 / elevation −90, and the bottom-up image
orientation of `mujoco_py`'s `sim.render`. Planning evals feed env renders to
an encoder trained on dataset frames, so this parity is load-bearing:
the default free camera (1.5× distance, upright orientation) costs point-maze
planning ~40+ success points.

Note the coordinate frame: `qpos` is **relative to the particle body origin at
world (1.2, 1.2)** — maze cell `(w, h)` has its world center at
`(w + 1, h + 1)`, i.e. qpos `(w − 0.2, h − 0.2)`.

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

- "Reached the goal cell": half a cell in the maze grid.
- Velocities are ignored by success but inflate `metrics["state_dist"]`; goal
  states sampled by the wrapper carry random velocities, so `state_dist` at
  success is typically far above 0.5.

This threshold is a science constant — planning success rates are only
comparable across runs (and to the papers) if it never drifts. It is pinned by
`tests/envs/test_pointmaze.py::TestSuccessCriterion`; change either only
together, with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports `goal_distance`, the geodesic: the shortest path
around the walls, straight when the goal is in view, from a visibility graph
over the wall-cell corners built once per maze; and `straight_distance`, the
straight line, which understates the geodesic whenever a wall lies between the
two. A point where two wall cells touch only at a corner has no width, so the
geodesic goes around it. `goal_distance` is a measure, not the success test:
success stays the straight-line test, and near a wall corner a success can sit
slightly more than 0.5 from its goal along the maze. A position inside a wall
is an error. With the `dset` task source, `min_start_measures: {goal_distance: d}`
keeps only segments whose start lies at least `d` along the maze from its goal.
