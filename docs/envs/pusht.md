# PushT / PushObj

Push a block into a goal zone with a circular agent, in a pymunk 2-D physics
world rendered at 512px and resized with cv2 (the resize is part of the
observation function — never swap it). `pusht` and `pushobj` share the env
class (`jepa_agent.envs.pusht.PushTAgentEnv`); PushObj differs only in the
dataset/goal segments and the block shapes exercised at eval time.

| | |
|---|---|
| registry names | `pusht`, `pushobj` (gymnasium ids for the raw sim: `jepa_agent/PushT-v0`, `jepa_agent/PushObj-v0`) |
| state | `[agent_x, agent_y, block_x, block_y, angle, (vel_x, vel_y)]` — velocities with `with_velocity=true` |
| action | 2-D agent target position (PD-controlled), pixel space |
| observation | `visual` uint8 HWC (`render_size`, default 224), `proprio` = agent position (+velocity) |
| knobs (constructor kwargs) | `shape` (block: T/I/L/Z/square/small_tee), `color`, `agent_color`, `goal_color`; image corruption is `make_env(..., corruption=...)` (env-boundary wrapper) |
| per-episode `reset` params | `shape`, `color`, `agent_color`, `goal_color` (override the constructor value for one episode; a knob left out reverts to it) |
| dataset | `jepa_agent.data.envs.pusht` — mp4 episodes via torchcodec + precomputed stats |
| vectorization | gymnasium surface -> Sync or Async |

## Success criterion

Success is a **conjunction** over positions and block orientation:

```
success  iff  ‖goal[:4] − cur[:4]‖ < 20 px  AND  wrapped |goal[4] − cur[4]| < π/9
```

- The position term is a joint L2 over agent + block positions (4 dims).
- The angle difference wraps around 2π: raw values ε and 2π − ε are 2ε apart.
- Velocities never affect success; `metrics["state_dist"]` is the L2 over the
  full state and does include them.

These thresholds are science constants — planning success rates are only
comparable across runs (and to the papers) if they never drift. They are
pinned by `tests/envs/test_pusht.py::TestSuccessCriterion`; change either only
together, with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports, in pixels and radians: `goal_distance`, the
agent-plus-block position gap that success thresholds at 20 px;
`block_distance` and `block_rotation`, the block's translation and shorter-arc
rotation to the goal pose; and `contact`, 1.0 where the agent disc lies within
the agent radius plus a 1 px slop of the block's polygons, read from the sim's
own pymunk bodies for the episode's shape, the one the last reset set (the task
sources reset to a segment's params before measuring), else the constructor's.
With the `dset` task source, `min_mean_measures: {contact: 0.2}`
keeps only segments in which the agent touches the block in at least a fifth
of the frames, and `min_start_measures: {block_distance: 20}` only those whose
block has to move.

## Dataset segments

`task_source=dset` draws a planning task from a `goal_H`-step segment of the
dataset. Whether such a segment asks for manipulation at all (issue #19) shows
in two measures, here over every segment of 25 env steps of `pusht_noise`, one
segment per start frame (`scripts/pusht_segment_stats.py`):

| | train | val |
|---|---|---|
| episodes / frames | 18,685 / 2,336,736 | 21 / 2,514 |
| segments of 25 steps | 1,869,611 | 1,989 |
| contact ratio, mean over segments | 0.46 | 0.49 |
| frames with agent-block contact | 42% | 46% |
| segments with no contact | 12% | 6% |
| block translation, start to goal | 40.2 px (median 25.4, 5-95% 0-130) | 35.0 px (median 24.1, 5-95% 0-115) |
| block rotation, start to goal | 0.39 rad (median 0.20, 5-95% 0-1.34) | 0.49 rad (median 0.24, 5-95% 0-1.63) |

A frame is in contact when the agent centre lies within the agent radius
(15 px) plus 1 px of the block's polygons, read from the env's own pymunk
bodies; a segment's contact ratio is the share of its 25 frames in contact,
from the start frame up to the goal. Block translation is the distance between
the block's position at the start and at the goal frame; rotation is the
shorter arc between the two angles. The two splits look alike: contact in
under half the frames, one segment in eight (train) or sixteen (val) without
any contact, and a median block displacement of about 25 px against the 20 px
success radius, with the mean pulled up by a long tail.

```bash
python scripts/pusht_segment_stats.py --data-path $DATASET_DIR/pusht_noise
```
