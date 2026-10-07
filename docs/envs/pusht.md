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
agent-plus-block position gap that success thresholds at 20 px (success also
needs the block's rotation, so this is a measure, not the success test);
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
dataset, and the AdaJEPA project plans on pre-sampled pools of such segments
(`task_source=segments`). Whether a segment asks for manipulation at all
(issue #19) shows in two measures, computed by `scripts/pusht_segment_stats.py`
over every segment of 25 env steps, one per start frame: the share of the
segment's frames in which the agent touches the block, and how far the block
moves between the segment's first and last state.

Contact and the block's distances are the env's own `measure` (above), one env
per block shape; a segment's contact ratio is the share of its 26 frames, start
through goal, in contact. The goal frame counts because the
contact-free segments are approach windows, the agent moving toward the block
before the first touch, and the window whose goal frame is that first touch
is the boundary case: counting it moves the no-contact share by about one
point in the collections and halves it in the filtered pools, while the mean
contact ratio moves by at most 0.01. Block translation is the distance
between the block's position at the start and at the goal frame; rotation is
the shorter arc between the two angles. Cells give the mean with the median in
brackets; the 5-95% ranges are in the script's JSON output.

Three collections, each with the loader's `train` and `val` split.
`pusht_noise` is the DINO-WM PushT data, T only: expert trajectories, with
random noise added to the actions in `train` and none in `val`. `pushobj`
(AdaJEPA: 4,000 episodes each of T, L, Z and +) and `pushtonly` (the same
size, T only) replay the `pusht_noise` actions on their shapes from the same
initial states, with a bias that steers the agent toward the block at every
step, so contact is frequent but not guaranteed: it starts near zero at the
first frame and reaches about 70% of frames from frame 40 on, and the few
contact-free segments sit early in their episodes.

| | `pusht_noise` train | val | `pushobj` train | val | `pushtonly` train | val |
|---|---|---|---|---|---|---|
| episodes | 18,685 | 21 | 16,000 | 100 | 16,000 | 100 |
| frames | 2,336,736 | 2,514 | 2,000,168 | 12,390 | 2,000,168 | 12,390 |
| segments of 25 steps | 1,869,611 | 1,989 | 1,600,168 | 9,890 | 1,600,168 | 9,890 |
| contact ratio, mean over segments | 0.46 | 0.50 | 0.64 | 0.64 | 0.60 | 0.61 |
| frames with agent-block contact | 42% | 46% | 61% | 61% | 57% | 57% |
| segments with no contact | 11% | 5% | 2% | 3% | 3% | 3% |
| block translation, px | 40.2 (25.4) | 35.0 (24.1) | 120.4 (113.8) | 118.8 (113.1) | 112.3 (105.2) | 113.0 (103.5) |
| block rotation, rad | 0.39 (0.20) | 0.49 (0.24) | 0.63 (0.45) | 0.62 (0.43) | 0.71 (0.51) | 0.67 (0.47) |

In every collection the two splits agree. The AdaJEPA collections move the
block about three times as far per segment as `pusht_noise`, with contact in
about 60% of frames and at most 3% of segments without any contact; in
`pusht_noise` 11% (train) and 5% (val) of the segments never touch the
block, and the median displacement of about 25 px sits just above the 20 px
success radius.

AdaJEPA's planning tasks are the pools `pushobj/val_<shape>/plan_targets.pkl`,
1,000 segments of 25 steps per shape, of which a run samples `n_evals`. The
pools were sampled from the per-shape val episodes with a filter: a segment is
kept only if the simulator reports at least one agent-block contact while its
actions replay, and the agent and block stay 50 px clear of the arena walls.

| pool | contact ratio | no contact | block translation, px | block rotation, rad |
|---|---|---|---|---|
| `val_T` | 0.64 | 0.1% | 120.5 (116.4) | 0.73 (0.52) |
| `val_L` | 0.63 | 0.4% | 122.7 (116.6) | 0.36 (0.25) |
| `val_Z` | 0.67 | 0.4% | 126.7 (122.6) | 0.56 (0.40) |
| `val_+` | 0.72 | 0.3% | 138.5 (136.9) | 0.59 (0.46) |
| `val_I` | 0.74 | 0.3% | 123.1 (118.6) | 1.02 (0.93) |
| `val_small_tee` | 0.59 | 0.4% | 115.4 (100.8) | 0.37 (0.24) |
| `val_square` | 0.69 | 0.4% | 111.8 (107.2) | 0.96 (0.85) |

The pools match the `pushobj` splits in contact and displacement; rotation
varies with the shape, from about 0.4 rad for L and the small tee to about
1 rad for I and the square. Every pool task has a contact by the filter's
simulator criterion; the frame-level measure finds 99.6%-99.9% because a
touch can fall between two recorded frames (the env runs 10 physics substeps
per step), leaving a recorded gap of a few pixels.

```bash
python scripts/pusht_segment_stats.py --data-path $DATASET_DIR/pusht_noise
python scripts/pusht_segment_stats.py --data-path $DATASET_DIR/pushobj \
    --segments $DATASET_DIR/pushobj/val_{T,L,Z,+,I,small_tee,square}/plan_targets.pkl
```
