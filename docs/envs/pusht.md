# PushT / PushObj

PushT is a 2-D pushing task in a pymunk physics world: a circular agent pushes
a block into a goal zone. `pusht` and `pushobj` share the env class
`jepa_agent.envs.pusht.PushTAgentEnv`. PushObj differs only in its dataset, its
goal segments and the block shapes it uses at eval time.

![Four training episodes of PushT.](../assets/data/pusht.webp)

*Four training episodes of PushT.*

## Interface

| | |
|---|---|
| registry names | `pusht`, `pushobj`. The gymnasium ids `jepa_agent/PushT-v1` and `jepa_agent/PushObj-v1` (after `import jepa_agent.envs.registration`) and `jepa_agent.make("pusht")` build the goal-reaching episode view. The `-v0` ids expose the raw sim and are deprecated |
| state | `[agent_x, agent_y, block_x, block_y, angle, (vel_x, vel_y)]`, the agent velocity present with `with_velocity=true` |
| action | 2-D offset of the agent's target position, scaled by 100 px and added to the agent position. A PD controller tracks the target |
| observation | `visual` uint8 HWC at `render_size` (default 224); `proprio` = agent position, plus velocity when present |
| constructor knobs | `with_velocity` (default true), `with_target`, `render_size`, `shape` (block: T, I, L, Z, +, square, small_tee), `color`, `agent_color`, `goal_color` |
| per-episode `reset` params | `shape`, `color`, `agent_color`, `goal_color`, each overriding the constructor value for one episode. A knob left out reverts to the constructor value |
| dataset | LeRobot v3.0 collection with mp4 video. Actions and proprio normalize with the train split's statistics, or with DINO-WM's constants under `+dataset.stats_from=constants` |
| vectorization | gymnasium surface, so Sync or Async |

Image corruption is a wrapper, set with `make_env(..., corruption=...)`.

## Simulation

The env renders at 512 px and resizes the frame with cv2 to `render_size`. Keep
the resize if you change the renderer. Each env step runs 10 physics substeps.

## Success criterion

```
success  iff  ‖goal[:4] − cur[:4]‖ < 20 px  AND  wrapped |goal[4] − cur[4]| < π/9
```

Velocities never affect success, but `metrics["state_dist"]`, the L2 distance
over the full state, includes them. The thresholds are science constants,
pinned by `tests/envs/test_pusht.py::TestSuccessCriterion`.

## Measures

`measure(state, goal)` reports these measures in pixels and radians, for task
filters and diagnostics.

```
goal_distance   = ‖goal[:4] − cur[:4]‖          (the position term of success)
block_distance  = ‖goal[2:4] − cur[2:4]‖
block_rotation  = wrapped |goal[4] − cur[4]|
contact         = 1.0 if the agent disc touches the block, to within 1 px, else 0.0
```

With `task_source=dset`, `min_mean_measures: {contact: 0.2}` keeps only
segments in which the agent touches the block in at least a fifth of the
frames. `min_start_measures: {block_distance: 20}` keeps only segments whose
block has to move.

## Goals

`task_source=dset` draws a planning task from a `goal_H`-step segment of the
dataset. AdaJEPA plans on pre-sampled pools of such segments with
`task_source=segments` and `segments_path`; see
[Planning pools](#planning-pools).

## Dataset

There are three collections, each with a `train` and a `val` split.

- `pusht_noise` is the DINO-WM PushT data, T shape only, from DINO-WM's release
  on [OSF](https://osf.io/bmw48/). It holds expert trajectories, with random
  noise added to the actions in `train` and none in `val`.
- `pushobj` is AdaJEPA's collection, with 4,000 episodes each of T, L, Z and +.
- `pushtonly` has the same size as `pushobj`, with T only.

`pushobj` and `pushtonly` replay the `pusht_noise` actions on their shapes from
the same initial states. They add a bias that steers the agent toward the block
at every step, so contact is frequent but not guaranteed.

`pusht_noise` is on the Hub in LeRobot v3.0 as `jepa-agent/pusht_dinowm_noise`;
`bin/ja data fetch pusht_noise --repo jepa-agent/pusht_dinowm_noise` downloads it
into `$DATASET_DIR/pusht_noise`. `pushobj` is in a private lab repo,
`agentic-learning-ai-lab/jepa-agent-pushobj`, and `pushtonly` is not on the Hub.

### Segment statistics

`scripts/diagnostics/pusht_segment_stats.py` measures whether a segment asks for
manipulation at all. Over every 25-step segment, one per start frame, it
reports the share of the 26 frames in which the agent touches the block, and
how far the block moves from the start frame to the goal frame.

The AdaJEPA collections move the block about three times as far per segment as
`pusht_noise`, with contact in about 60% of frames. Cells give the mean, with
the median in brackets. The script's JSON output (`--out`) adds the 5-95%
ranges and the contact share by frame index.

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

In `pusht_noise`, the median block translation of about 25 px is close to the
20 px success threshold. That threshold applies to the agent-plus-block gap,
which is never smaller than the block's own translation.

Contact tends to start some way into an episode. In `pushobj` train the agent
touches the block in 9% of the episodes at frame 0, 34% at frame 10 and 73% at
frame 40, and contact-free segments start at frame 16 in the median, against 50
for all segments. `pushtonly` is similar.

### Planning pools

AdaJEPA's planning tasks are the pools
`pushobj/val_<shape>/meta/jepa_agent/plan_targets.pkl`. Each pool holds 1,000
segments of 25 steps for one shape, and a run samples `n_evals` of them. Each
pool was sampled uniformly from its shape's val episodes with seed 42. The
sampler replayed each segment from its recorded start and kept it only if the
agent touched the block at least once and the agent and block stayed 50 px
clear of the arena walls.

| pool | contact ratio | no contact | no contact, goal frame left out | block translation, px | block rotation, rad |
|---|---|---|---|---|---|
| `val_T` | 0.64 | 0.1% | 0.4% | 120.5 (116.4) | 0.73 (0.52) |
| `val_L` | 0.63 | 0.4% | 0.6% | 122.7 (116.6) | 0.36 (0.25) |
| `val_Z` | 0.67 | 0.4% | 0.8% | 126.7 (122.6) | 0.56 (0.40) |
| `val_+` | 0.72 | 0.3% | 0.4% | 138.5 (136.9) | 0.59 (0.46) |
| `val_I` | 0.74 | 0.3% | 0.3% | 123.1 (118.6) | 1.02 (0.93) |
| `val_small_tee` | 0.59 | 0.4% | 1.0% | 115.4 (100.8) | 0.37 (0.24) |
| `val_square` | 0.69 | 0.4% | 0.7% | 111.8 (107.2) | 0.96 (0.85) |

The pools match the `pushobj` splits in contact and displacement. The 0.1% to
0.4% of pool tasks with no contact most likely touch the block between two
recorded frames, because the sampler checks all 10 physics substeps.

### Statistics inputs

These commands produce the tables above.

```bash
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pusht_noise
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pushobj \
    --segments $DATASET_DIR/pushobj/val_{T,L,Z,+,I,small_tee,square}/meta/jepa_agent/plan_targets.pkl
python scripts/diagnostics/pusht_segment_stats.py --data-path $DATASET_DIR/pushtonly
```

The script reads LeRobot v3.0 splits, so `pushtonly` needs a converted copy.
The tables come from the raw files below, whose states match the converted
rows.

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
