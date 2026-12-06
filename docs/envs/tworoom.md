# TwoRoom

TwoRoom is a 2-D navigation task with two rooms separated by a vertical wall
with a door, as in the DINO-WM "wall" task. A dot moves by continuous
displacement actions and is clipped against the walls, the door edges and the
borders. The env class is `jepa_agent.envs.tworoom.TwoRoomAgentEnv`.

## Interface

| | |
|---|---|
| registry name | `tworoom` |
| state | `[dot_x, dot_y]` on the raw 65 px grid |
| action | 2-D displacement, doubled by the transition (`next = pos + 2·action`) |
| observation | `visual` float32 HWC in [0, 255] at `render_size` (default 224); `proprio` = dot position |
| constructor knobs | `wall_location` (default 32), `door_location` (default 30), `render_size` |
| per-episode `reset` params | `wall_location`, `door_location`, the dataset's per-trajectory layout. A knob left out reverts to the constructor value |
| dataset | LeRobot v3.0 collection (`wall_single`) with lossless video, with each episode's wall and door layout |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 4.5 px   (on the raw 65 px grid)
```

The state is the dot position, so `metrics["state_dist"]` is the same distance
that success thresholds.

The threshold is a science constant, pinned by
`tests/envs/test_tworoom.py::TestSuccessCriterion`. Change the two together,
with a CHANGELOG entry.

## Goals

`sample_random_goal_state` places the goal in the other room from the start,
so a success means the dot passed through the door.

```text
# sketch of TwoRoomAgentEnv.sample_random_start_state and sample_random_goal_state
# both from DotWallEnv.generate_random_state(seed, the episode's wall)
left, right = a uniform point in each room, 2 · dot_std from the walls
start = left or right, with probability 1/2 each
goal = whichever of left and right lies across the wall from the start
```
