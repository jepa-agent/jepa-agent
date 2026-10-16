# TwoRoom

TwoRoom is a 2-D navigation task with two rooms separated by a vertical wall
with a door, as in the DINO-WM "wall" task. A Gaussian dot moves by
continuous displacement actions and is clipped against the walls, the door
lips and the borders. The env class is
`jepa_agent.envs.tworoom.TwoRoomAgentEnv`, and its float resize to
`render_size` matches the data-collection pipeline exactly.

## Interface

| | |
|---|---|
| registry name | `tworoom` |
| state | `[dot_x, dot_y]` on the raw 65px grid |
| action | 2-D displacement, doubled by the transition function (`next = pos + 2·action`) |
| observation | `visual` float32 HWC in [0, 255] at `render_size` (default 224); `proprio` = dot position |
| constructor knobs | `wall_location`, `door_location` |
| per-episode `reset` params | `wall_location`, `door_location`: the dataset's per-trajectory layouts. A knob left out reverts to the constructor value |
| dataset | LeRobot v3.0 collection with lossless video; each episode records its wall and door layout |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 4.5 px   (on the raw 65px grid)
```

The state is the 2-D dot position, so `metrics["state_dist"]` equals the
distance that success thresholds.

The threshold is a science constant, because planning success rates are
comparable across runs only while it stays fixed.
`tests/envs/test_tworoom.py::TestSuccessCriterion` pins it, so change the
threshold and the test together, with a CHANGELOG entry.

## Goals

`sample_random_goal_state` always places the goal in the other room from the
start, so a success means that the dot crossed through the door.
