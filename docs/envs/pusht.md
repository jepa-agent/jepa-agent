# PushT / PushObj

PushT is a 2-D pushing task in a pymunk physics world, in which a circular
agent pushes a block into a goal zone. `pusht` and `pushobj` share the env
class `jepa_agent.envs.pusht.PushTAgentEnv`, and PushObj differs only in its
dataset, its goal segments and the block shapes it uses at eval time.

The env renders at 512px and resizes the frame with cv2. The resize is part of
the observation function, so keep it when you change the renderer.

## Interface

| | |
|---|---|
| registry names | `pusht`, `pushobj`. `ja.make("pusht")` builds the goal-reaching episode view; the gymnasium ids `jepa_agent/PushT-v1` and `jepa_agent/PushObj-v1` build the same after `import jepa_agent.envs.registration`; the `-v0` ids expose the raw sim and are deprecated |
| state | `[agent_x, agent_y, block_x, block_y, angle, (vel_x, vel_y)]`; the velocities are present with `with_velocity=true` |
| action | 2-D offset of the agent's target position, scaled by 100 px and added to the agent position; a PD controller tracks the target |
| observation | `visual` uint8 HWC at `render_size` (default 224); `proprio` = agent position, plus velocity when present |
| constructor knobs | `shape` (block: T, I, L, Z, +, square, small_tee), `color`, `agent_color`, `goal_color` |
| per-episode `reset` params | `shape`, `color`, `agent_color`, `goal_color`, each overriding the constructor value for one episode. A knob left out reverts to the constructor value |
| dataset | LeRobot v3.0 collection with mp4 video; actions and proprio normalize with the train split's statistics, or the DINO-WM constants with `dataset.stats_from=constants` |
| vectorization | gymnasium surface, so Sync or Async |

Image corruption is a wrapper at the env boundary, set with
`make_env(..., corruption=...)` rather than a constructor knob.

## Success criterion

Success needs both the positions and the block orientation to match.

```
success  iff  ‖goal[:4] − cur[:4]‖ < 20 px  AND  wrapped |goal[4] − cur[4]| < π/9
```

- The position term is a joint L2 distance over the agent and block positions,
  four dimensions in all.
- The angle difference wraps around 2π, so raw angles ε and 2π − ε are 2ε
  apart.
- Velocities never affect success, but `metrics["state_dist"]` is the L2
  distance over the full state and does include them.

These thresholds are science constants, because planning success rates are
comparable across runs and with the papers only while they stay fixed.
`tests/envs/test_pusht.py::TestSuccessCriterion` pins them, so change the
thresholds and the test together, with a CHANGELOG entry.

## Measures

`measure(state, goal)` reports these measures in pixels and radians, for use
in task filters and diagnostics.

- `goal_distance` is the agent-plus-block position gap that success
  thresholds at 20 px. Success also needs the block's rotation, so this is a
  measure, not the success test.
- `block_distance` is the block's translation to the goal pose, and
  `block_rotation` its shorter-arc rotation.
- `contact` is 1.0 when the agent disc touches the block, to within 1 px,
  for the block shape of the episode being measured.

With the `dset` task source, `min_mean_measures: {contact: 0.2}` keeps only
segments in which the agent touches the block in at least a fifth of the
frames, and `min_start_measures: {block_distance: 20}` keeps only segments
whose block has to move.

## Goals

`task_source=dset` draws a planning task from a `goal_H`-step segment of the
dataset. The AdaJEPA project plans on pre-sampled pools of such segments with
`task_source=segments`, and Planning pools describes how the pools were
drawn.

## Dataset

There are three collections, each with the loader's `train` and `val` split.

- `pusht_noise` is the DINO-WM PushT data, with the T shape only. It holds
  expert trajectories, with random noise added to the actions in `train` and
  none in `val`.
- `pushobj` is AdaJEPA's collection, with 4,000 episodes each of T, L, Z and
  +, and `pushtonly` has the same size with T only. Both replay the
  `pusht_noise` actions on their shapes from the same initial states. They add
  a bias that steers the agent toward the block at every step, so contact is
  frequent but not guaranteed.

`pusht_noise` is DINO-WM's release on [OSF](https://osf.io/bmw48/), and
`pusht_noise` and `pushobj` are converted to LeRobot v3.0 and published
privately as `agentic-learning-ai-lab/jepa-agent-pusht_noise` and
`jepa-agent-pushobj`. Each split's `meta/jepa_agent/` folder holds an
unchanged copy of its planning pool, while `pushtonly` is not on the Hub.

### Segment measures

Two measures show whether a segment asks for manipulation at all.
The first is the share of the segment's frames in which the agent touches the
block. The second is how far the block moves between the segment's first and
last state. `scripts/diagnostics/pusht_segment_stats.py` computes both over every segment
of 25 env steps, one per start frame.

Contact and the block distances come from the env's own `measure`, with one
env per block shape. A segment's contact ratio is the share of its 26 frames,
start through goal, that are in contact. Block translation is the distance
between the block's position at the start and at the goal frame, and rotation
is the shorter arc between the two angles.

Leaving the goal frame out of the contact ratio adds a window to the
no-contact share only when its one touch is at the goal frame. That share
therefore rises by at most one point, as the table's second no-contact row
shows, and the mean contact ratio moves by at most 0.004.

### Segment statistics

The AdaJEPA collections ask for more manipulation than `pusht_noise`. They move
the block about three times as far per segment and have contact in about 60%
of frames. Cells give the mean, with the median in brackets. The script's JSON output
(`--out`) also has the 5-95% ranges, the contact share by frame index and from
each frame index on, and the start frames of the contact-free segments quoted
below.

| | `pusht_noise` train | val | `pushobj` train | val | `pushtonly` train | val |
|---|---|---|---|---|---|---|
| episodes | 18,685 | 21 | 16,000 | 100 | 16,000 | 100 |
| frames | 2,336,736 | 2,514 | 2,000,168 | 12,390 | 2,000,168 | 12,390 |
| segments of 25 steps | 1,869,611 | 1,989 | 1,600,168 | 9,890 | 1,600,168 | 9,890 |
| contact ratio, mean over segments | 0.46 | 0.50 | 0.64 | 0.64 | 0.60 | 0.61 |
| frames with agent-block contact | 42% | 46% | 61% | 61% | 57% | 57% |
| segments with no contact | 11.5% | 5.5% | 2.4% | 3.4% | 2.8% | 3.0% |
| segments with no contact, goal frame left out | 12.3% | 6.5% | 2.8% | 3.8% | 3.2% | 3.3% |
| block translation, px | 40.2 (25.4) | 35.0 (24.1) | 120.4 (113.8) | 118.8 (113.1) | 112.3 (105.2) | 113.0 (103.5) |
| block rotation, rad | 0.39 (0.20) | 0.49 (0.24) | 0.63 (0.45) | 0.62 (0.43) | 0.71 (0.51) | 0.67 (0.47) |

The two splits agree in every collection. In the AdaJEPA collections, at most
3.4% of segments have no contact.
In `pusht_noise`, 11.5% of the train segments and 5.5% of the val segments
never touch the block. Its median block translation of about 25 px is close to
the 20 px success threshold. That threshold applies to the joint
agent-plus-block position gap, which is never smaller than the block's own
translation.

Contact tends to start some way into an episode. In `pushobj` train the agent touches the
block in 9% of the episodes at frame 0, 34% at frame 10 and 73% at frame 40.
It touches the block in 67% of all frames from frame 40 on. The contact-free
segments start at frame 16 in the median, against 50 for all segments.
`pushtonly` train is similar, with 9%, 36% and 70%, 61% from frame 40 on, and
contact-free segments starting at frame 35.

### Planning pools

AdaJEPA's planning tasks are the pools
`pushobj/val_<shape>/meta/jepa_agent/plan_targets.pkl`. Each pool holds 1,000
segments of 25 steps for one shape, and a run samples `n_evals` of them. Each
pool was sampled from its shape's val episodes with seed 42
(`random.Random(42)`, recorded in the file).

The sampler drew an episode and a start offset uniformly, then replayed the
segment's 25 actions in the simulator from the recorded start. It kept the
segment only if the agent touched the block at least once and the agent and
block stayed 50 px clear of the arena walls, and it stopped at 1,000 kept
segments.

| pool | contact ratio | no contact | no contact, goal frame left out | block translation, px | block rotation, rad |
|---|---|---|---|---|---|
| `val_T` | 0.64 | 0.1% | 0.4% | 120.5 (116.4) | 0.73 (0.52) |
| `val_L` | 0.63 | 0.4% | 0.6% | 122.7 (116.6) | 0.36 (0.25) |
| `val_Z` | 0.67 | 0.4% | 0.8% | 126.7 (122.6) | 0.56 (0.40) |
| `val_+` | 0.72 | 0.3% | 0.4% | 138.5 (136.9) | 0.59 (0.46) |
| `val_I` | 0.74 | 0.3% | 0.3% | 123.1 (118.6) | 1.02 (0.93) |
| `val_small_tee` | 0.59 | 0.4% | 1.0% | 115.4 (100.8) | 0.37 (0.24) |
| `val_square` | 0.69 | 0.4% | 0.7% | 111.8 (107.2) | 0.96 (0.85) |

The pools match the `pushobj` splits in contact and displacement. Rotation
varies with the shape, from about 0.4 rad for L and the small tee to about
1 rad for I and the square.

The filter counts a collision that the physics engine reports at any of the 10
substeps of a step, while the measure reads only the recorded frames. For that
reason 0.1% to 0.4% of the pool tasks show no contact in any frame, although
the filter saw a touch. A touch between two recorded frames is the likely
cause, but the script does not check it.

### Statistics inputs

These commands produce the numbers in the tables above.

```bash
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pusht_noise
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pushobj \
    --segments $DATASET_DIR/pushobj/val_{T,L,Z,+,I,small_tee,square}/meta/jepa_agent/plan_targets.pkl
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pushtonly
```

The script reads the `observation.state` column of a LeRobot v3.0 split, so
the `pushtonly` command needs a converted copy of that collection. The numbers
above were computed from the files below before the conversion, and the
converted states are the same rows. The script's JSON records the checksums of
the parquet files it reads.

```text
e539d89d18637f5d35cf429c13ba04ce9a578d208e3e8a8d93043ea60213042e  pusht_noise/train/states.pth
60b98f3e84b05717f088948b895a8c37debc93a0f46f16887bd749fbb87681a1  pusht_noise/train/seq_lengths.pkl
7ef3ab74983415802e342642e41bf6429b927d3fff7a54db15da74745dd2fcb0  pusht_noise/val/states.pth
ed0218e14c639d254f318419e314799cc063499e6984cd4c080555a004fba40f  pusht_noise/val/seq_lengths.pkl
531df57dfcfbc9880cabac20d74afb75f759627680c746cf053539c506341e6e  pushobj/train/states.pth
d1fd8b3796d7350aca6e4f509068e399eb14c2b3565bafbebdf8eb8cf7ee5829  pushobj/train/seq_lengths.pkl
a27945a83ae236e63d2a0af6b525c2f2c743989053c6ca4cc59524f1a9366a9f  pushobj/train/shapes.pkl
70ce7d3b5062d4aa3f57386781717502493d13c997fa5b448c42ad86886c4483  pushobj/val/states.pth
f359bf5f15f818e98ee404a511001404feed9afe5cb198e4a3734cdd80b6d1e6  pushobj/val/seq_lengths.pkl
b4a56612e3067d940f5585ba19e8513d5d9fc2f4f835262ffd2dde40682cc07c  pushobj/val/shapes.pkl
f08486da48f7a6961e3d0035b48d9cd13515c0322bbacaf9dd9f973bf7bad624  pushobj/val_T/plan_targets.pkl
f79eafb969c42be8a9d4ae87e8f1c17b3ffeb3a7c119de62c4815fcec6bda80a  pushobj/val_L/plan_targets.pkl
4d822d44f0bfad071a635070b1ce2a2d84f2b44315902e913b4f9e0bad0eb5c2  pushobj/val_Z/plan_targets.pkl
19c786cfa2dd2845eb1bf33a9d0779c256206532606ba55ce693bb697fdd1eac  pushobj/val_+/plan_targets.pkl
a24f92689d55ccd57b5a3ce65f10ff8343bf5827bc960c10197fe6949cd17070  pushobj/val_I/plan_targets.pkl
85695378ebf9961e0e8d1f9e5eb74cf04b39a90609a7024e040dabfe29529a08  pushobj/val_small_tee/plan_targets.pkl
bae38aff214a9e9c7025ef0ad905c042bd35715ec480dc8c08cf218d690000d5  pushobj/val_square/plan_targets.pkl
3920c463fde1f917c989fd89020e68b3a32c9001ec94961b342fc15025ad520b  pushtonly/train/states.pth
d1fd8b3796d7350aca6e4f509068e399eb14c2b3565bafbebdf8eb8cf7ee5829  pushtonly/train/seq_lengths.pkl
b7f3f03fff9a4a9a70ace26afc541df718b7a6f4d1d762948a27864ba29db8f9  pushtonly/train/shapes.pkl
d51ae644ec0e978dcc91bc3930d22f2c40903d1fe31896870b6aa300a184af0f  pushtonly/val/states.pth
f359bf5f15f818e98ee404a511001404feed9afe5cb198e4a3734cdd80b6d1e6  pushtonly/val/seq_lengths.pkl
6b4129dcdef4dc3ad38790c99c734e3ea561291add2d2e51800c943836ebf424  pushtonly/val/shapes.pkl
```
