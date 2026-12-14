# DM Control visual-state goals

The DM Control env covers three tasks from the DeepMind Control Suite. Each task
uses the suite's MuJoCo model and camera, but planning targets a recorded future
observation rather than the suite reward.

<video controls autoplay loop muted playsinline width="100%" src="../assets/data/dmc_reacher.mp4"></video>

*Four training episodes of Reacher.*

## Interface

| | |
|---|---|
| registry names | one per task, listed below |
| requires | `jepa-agent[envs-dmc]` |
| state | `qpos ‖ qvel`, stored as float64; widths in the task table below |
| action | in [−1, 1]; one action spans `action_repeat` suite control steps (default 2) |
| observation | `visual` uint8 HWC at `render_size` (default 84), which the shared preprocessor resizes to the model input; `proprio` = state as float32 |
| constructor knobs | `render_size`, `action_repeat`, `camera_id`, `density_scale`, `damping_scale`; Reacher adds `hide_target` (default true) and `floor_texture_anchor` |
| per-episode `reset` params | none |
| dataset | LeRobot v3.0 collection with lossless frames; see Dataset |
| vectorization | `SyncVectorAgentEnv` only, because DM Control's render contexts are not fork-safe |

| registry name | suite task | state | action | success |
|---|---|---:|---:|---|
| `dmc_reacher_hard` | `reacher/hard` | 4-D | 2-D | joint and fingertip pose |
| `dmc_cartpole_swingup` | `cartpole/swingup` | 4-D | 1-D | cart position and pole angle |
| `dmc_ball_in_cup_catch` | `ball_in_cup/catch` | 8-D | 2-D | cup and ball positions |

## Simulation

No task shows a target of its own. Reacher hides its randomly sampled red
target and leaves out the target-relative observation, and Cartpole has none.
Ball-in-cup's target sits inside the moving cup, so it stays in the scene.

### Reacher floor

MuJoCo 3.12 and later anchor a finite plane's texture at its corner, so
Reacher's floor shows one dark checker cell, where older versions show a 2x2
checker. `floor_texture_anchor=corner` draws the corner-anchored floor on any
version, `center` draws the older 2x2 checker on any version, and `native`
(default) follows the installed MuJoCo. To plan under an
older MuJoCo on data collected under 3.12 or later, such as the paper Reacher
collection, set `env.kwargs.floor_texture_anchor=corner`.

## Success criterion

Each criterion compares positions only, never velocities.

- Reacher: wrapped two-joint distance below 0.2 rad and fingertip distance
  below 0.05 m.
- Cartpole: cart-position error below 0.1 m and wrapped pole-angle error below
  0.1 rad.
- Ball-in-cup: cup-position and ball-position errors both below 0.05 m.

The thresholds are science constants, defined in `jepa_agent.envs.dmc.spec`
and pinned by `tests/envs/test_dmc.py`.

## Goals

A goal is a rendered frame plus the normal observation channels. The
temporal-straightening configs feed the full `qpos ‖ qvel` state as
proprioception for both the current and the goal observation, and
`model/proprio_encoder=none` gives a pixels-only model. Goals from dataset
segments are reachable by construction.

## Dataset

`python -m jepa_agent.data.envs.dmc.collect` writes a LeRobot v3.0 collection
with `train/` and `val/` datasets from a seeded 0.9 split, with lossless frames. The output
directory must not exist yet.

Row `t` holds frame and state `t` and the outgoing action that produces state
`t + 1`. States are stored as float64, so a row from the middle of a trajectory
replays the rest of the episode exactly.

This loop collects all three tasks. On a CPU host, set `MUJOCO_GL=osmesa`.

```bash
for env in dmc_reacher_hard dmc_cartpole_swingup dmc_ball_in_cup_catch; do
  MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
    python -m jepa_agent.data.envs.dmc.collect --env "$env" --output "$DATASET_DIR/$env" \
    --episodes 3000 --steps 100 --workers 8
done
```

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

Cartpole and Ball-in-cup are smoke-tested only, with no benchmark result. The
[reproduction guide](../../projects/temporal-straightening/reproduction.md#dm-control-reacher-baseline)
has the Reacher run and its results.
