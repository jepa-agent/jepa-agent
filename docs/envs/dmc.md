# DM Control visual-state goals

The DM Control integration supports three tasks from the DeepMind Control
Suite. Each task uses the suite's MuJoCo model and camera, but planning
targets a recorded future observation rather than the suite reward.

## Interface

| registry name | suite task | state (`qpos || qvel`) | action | success |
|---|---|---:|---:|---|
| `dmc_reacher_hard` | `reacher/hard` | 4-D | 2-D | joint and fingertip pose |
| `dmc_cartpole_swingup` | `cartpole/swingup` | 4-D | 1-D | cart position and pole angle |
| `dmc_ball_in_cup_catch` | `ball_in_cup/catch` | 8-D | 2-D | cup and ball positions |

All actions lie in `[-1, 1]`, and one stored action spans two suite control
steps by default. Frames are HWC uint8 images at 84 x 84 pixels, and the
shared preprocessor resizes them to the model input size. These environments
use `SyncVectorAgentEnv` only, because the render contexts of DM Control are
not fork-safe.

## Task targets

No task shows a separate target of its own, because the goal is a recorded
future observation. Reacher's independently sampled red target is hidden, and
its target-relative observation is left out. Cartpole has no separate target
at all. Ball-in-cup's
target is fixed inside the moving cup, so it is part of the scene rather than
an independent goal.

## Reacher floor

MuJoCo 3.12 anchors the texture of a finite plane at its corner instead of
its center. Reacher's 0.6 m floor therefore shows one dark cell of its 2 m
checker under MuJoCo 3.12 and later, and a 2x2 checker under older versions,
which differs by about 17/255 per pixel. The Reacher env option
`floor_texture_anchor` selects the floor: `native` (default) draws it as the
installed MuJoCo does, and `corner` draws the corner-anchored floor on any
version by shifting the floor texture before the first render. Data
collected under MuJoCo 3.12 or later, such as the paper Reacher collection,
needs `env.kwargs.floor_texture_anchor=corner` to plan under an older
MuJoCo, so that live renders match the training frames.

## Success criterion

Each criterion compares positions only, and velocities are reported but do
not affect success.

- Reacher: wrapped two-joint distance below 0.2 radians and fingertip distance
  below 0.05 m.
- Cartpole: cart-position error below 0.1 m and wrapped pole-angle error below
  0.1 radians.
- Ball-in-cup: the cup-position and ball-position errors are both below
  0.05 m.

The thresholds are defined in `jepa_agent.envs.dmc.spec`, and
`tests/envs/test_dmc.py` pins them so that success rates stay comparable
across runs.

## Goals

An `ObsGoal` contains a rendered goal frame and the normal observation
channels. The matched temporal-straightening configs also include the full
`qpos || qvel` state as proprioception, for both the current and the goal
observation, and `model/proprio_encoder=none` gives a pixels-only model.

Goals from dataset segments are reachable by construction, because the
recorded outgoing actions connect each initial frame to its goal frame.

## Dataset

The collector writes a LeRobot v3.0 collection with `train/` and `val/`
datasets, from a seeded 0.9 split, with lossless frames. It refuses to write
to an output directory that already exists.

Row `t` holds frame and state `t` and the outgoing action that produces the
next state. MuJoCo state is stored as float64, so a row from the middle of a
trajectory can replay the rest of the episode exactly, while the model reads
float32 proprioception.

These commands collect Cartpole and Ball-in-cup with eight workers each.

```bash
MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
  python -m jepa_agent.data.envs.dmc.collect \
  --env dmc_cartpole_swingup \
  --output "$DATASET_DIR/dmc_cartpole_swingup" \
  --episodes 3000 --steps 100 --workers 8

MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
  python -m jepa_agent.data.envs.dmc.collect \
  --env dmc_ball_in_cup_catch \
  --output "$DATASET_DIR/dmc_ball_in_cup_catch" \
  --episodes 3000 --steps 100 --workers 8
```

For Reacher, use `dmc_reacher_hard` and `$DATASET_DIR/dmc_reacher_hard`, and
on a CPU host with OSMesa installed, use `MUJOCO_GL=osmesa`. The collector
writes into a staging folder beside the output and appends its progress
there to `collection_progress.jsonl`, then removes the folder after conversion.

## Usage

Each task has a DINOv2 patch-token baseline config and an AggCos companion.

| task | baseline | AggCos |
|---|---|---|
| Reacher | `dmc_reacher` | `dmc_reacher_straighten` |
| Cartpole | `dmc_cartpole` | `dmc_cartpole_straighten` |
| Ball-in-cup | `dmc_ball_in_cup` | `dmc_ball_in_cup_straighten` |

```bash
python projects/temporal-straightening/train.py --config-name=dmc_cartpole
python projects/temporal-straightening/train.py --config-name=dmc_ball_in_cup
```

Cartpole and Ball-in-cup have smoke tests for collection, loading, training
and planning only, and no benchmark result is claimed for them. The
[reproduction guide](../../projects/temporal-straightening/reproduction.md#dm-control-reacher-baseline)
has the full Reacher run and its measured results.
