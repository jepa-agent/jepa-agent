# TwoRoom

Two rooms are separated by a vertical wall with a door, as in the DINO-WM
"wall" task. A Gaussian dot agent moves by continuous 2-D displacement actions
(`next = pos + 2·action`). It is clipped against walls, door lips and borders.
The env class is `jepa_agent.envs.tworoom.TwoRoomAgentEnv`.

Goals sampled by `sample_random_goal_state` always lie in the *other* room from
the start, so success implies crossing through the door.

| | |
|---|---|
| registry name | `tworoom` |
| state | `[dot_x, dot_y]` on the raw 65px grid |
| action | 2-D displacement (doubled by the transition function) |
| observation | `visual` float32 HWC in [0, 255] (`render_size`, default 224 — float resize matches the data-collection pipeline exactly), `proprio` = dot position |
| knobs (constructor kwargs) | `wall_location`, `door_location` |
| per-episode `reset` params | `wall_location`, `door_location` (the dataset's per-trajectory layouts; either alone, the other reverts to the constructor value) |
| dataset | `jepa_agent.data.envs.tworoom` — tensor episodes on disk, no video decoding |
| vectorization | no gymnasium surface -> `SyncVectorAgentEnv` only (`env.sync_only`) |

## Success criterion

```
success  iff  ‖goal[:2] − cur[:2]‖ < 4.5 px   (on the raw 65px grid)
```

The state is the 2-D dot position, so `metrics["state_dist"]` coincides with
the success distance.

The threshold is a science constant. Planning success rates are comparable
across runs only while it stays fixed.
`tests/envs/test_tworoom.py::TestSuccessCriterion` pins it. Change the
threshold and the test together, with a CHANGELOG entry.

## Measures

TwoRoom does not implement `measure`.
