# DM Control visual-state goals

The DM Control integration supports three tasks. Each task uses the suite's
MuJoCo model and camera, but planning targets a recorded future observation
rather than the suite reward.

| registry name | suite task | state (`qpos || qvel`) | action | success |
|---|---|---:|---:|---|
| `dmc_reacher_hard` | `reacher/hard` | 4-D | 2-D | joint and fingertip pose |
| `dmc_cartpole_swingup` | `cartpole/swingup` | 4-D | 1-D | cart position and pole angle |
| `dmc_ball_in_cup_catch` | `ball_in_cup/catch` | 8-D | 2-D | cup and ball positions |

All actions lie in `[-1, 1]`. One stored action spans two suite control steps
by default. Frames are HWC uint8 images at 84 x 84 pixels; the shared
preprocessor resizes them to the model input size. These environments use
`SyncVectorAgentEnv` because DM Control's render contexts are not fork-safe.

## Goal contract

An `ObsGoal` contains a rendered goal frame and the normal observation
channels. The matched temporal-straightening configs also include the full
`qpos || qvel` state as proprioception for both current and goal observations.
Use `model/proprio_encoder=none` for a pixels-only model.

The simulator keeps the raw float64 goal state separately for exact restoration
and success scoring; model proprioception remains float32. Reacher's
independently sampled red target is hidden, and its
target-relative observation is omitted. Cartpole has no separate target.
Ball-in-cup's target is fixed inside the moving cup, so it is part of the scene
rather than an independent goal.

Dataset-segment goals are reachable by construction: the recorded outgoing
actions connect each initial frame to its goal frame.

## Success criteria

Velocities are reported but do not affect success.

- Reacher: wrapped two-joint distance below 0.2 radians and fingertip distance
  below 0.05 m.
- Cartpole: cart-position error below 0.1 m and wrapped pole-angle error below
  0.1 radians.
- Ball-in-cup: both cup-position and ball-position errors below 0.05 m.

The thresholds are defined in `jepa_agent.envs.dmc.spec` and pinned by
`tests/envs/test_dmc.py`.

## Collection

The collector writes a LeRobot v3.0 collection with `train/` and `val/`
datasets (a seeded 0.9 split): it collects into a staging folder beside the
output, converts it (`jepa_agent.data.lerobot`, frames kind, lossless) and
removes the staging folder. MuJoCo state is stored as float64 so a
mid-trajectory row can replay the original suffix exactly; the loader derives
float32 proprioception for the model without downcasting the replay master.
Row `t` holds frame/state `t` and the outgoing action that produces the next
state. The collector's manifest (task identity, state layout, conventions)
rides in each split's sidecar and the loader checks it. The output directory
must not already exist.

```bash
MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
  python scripts/collect_dmc.py \
  --env dmc_cartpole_swingup \
  --output "$DATASET_DIR/dmc_cartpole_swingup" \
  --episodes 3000 --steps 100 --workers 8

MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
  python scripts/collect_dmc.py \
  --env dmc_ball_in_cup_catch \
  --output "$DATASET_DIR/dmc_ball_in_cup_catch" \
  --episodes 3000 --steps 100 --workers 8
```

Use `dmc_reacher_hard` and `$DATASET_DIR/dmc_reacher_hard` for Reacher. Use
`MUJOCO_GL=osmesa` on a CPU host with OSMesa installed. Collection progress is
appended to the staging folder's `collection_progress.jsonl`.

## Temporal-straightening configs

Each task has a DINOv2 patch-token baseline and an AggCos companion:

| task | baseline | AggCos |
|---|---|---|
| Reacher | `dmc_reacher` | `dmc_reacher_straighten` |
| Cartpole | `dmc_cartpole` | `dmc_cartpole_straighten` |
| Ball-in-cup | `dmc_ball_in_cup` | `dmc_ball_in_cup_straighten` |

```bash
python projects/temporal-straightening/train.py --config-name=dmc_cartpole
python projects/temporal-straightening/train.py --config-name=dmc_ball_in_cup
```

The new Cartpole and Ball-in-Cup paths have collection, loading, training, and
planning smoke coverage only. No benchmark result is claimed for them. The
[reproduction guide](../../projects/temporal-straightening/reproduction.md#dm-control-reacher-baseline)
contains the full Reacher run and measured results.
