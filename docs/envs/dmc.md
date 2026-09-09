# DM Control reacher

The first DeepMind Control Suite integration is `reacher/hard`, exposed as
`dmc_reacher_hard`. It uses the suite's two-link MuJoCo model and camera while
following this repository's goal-observation protocol rather than the suite's
native reward protocol.

| | |
|---|---|
| registry name | `dmc_reacher_hard` |
| state | `[shoulder_angle, wrist_angle, shoulder_velocity, wrist_velocity]` (`physics.get_state()`) |
| action | 2-D shoulder/wrist torque in `[-1, 1]`; one stored action spans `action_repeat=2` suite control steps by default |
| observation | `visual` uint8 HWC (`render_size`, default 84), `proprio` = the 4-D state; the shared preprocessor resizes both dataset and live frames to the model input size |
| shift axes | `dynamics` (`density_scale` scales arm/hand/finger mass and inertia; `damping_scale` scales joint damping) |
| native target | hidden in pixels; `to_target` is not exposed in proprio |
| dataset | `jepa_agent.data.envs.dmc`; collect with `scripts/collect_dmc.py` |
| vectorization | `SyncVectorAgentEnv` only initially (`env.sync_only`) |

## Goal contract

The agent receives an `ObsGoal`: a rendered goal frame plus the normal
observation channels. As with PushT, TwoRoom, and PointMaze, that includes goal
proprio when the model enables its proprio encoder; use
`model/proprio_encoder=none` for a pixels-only goal experiment. The simulator
separately binds the matching 4-D raw goal state for restoration and success
scoring. No separate privileged-state field enters `Feedback`; for this simple
task, however, the observable proprio channel contains the same qpos/qvel
values when proprio is enabled.

This makes the goal “make the arm look like this,” not “touch the suite's
random red target.” The target geom is transparent and the suite's
target-relative observation is omitted, so the current observation cannot leak
a second goal. Dataset-segment goals are reachable by construction because the
recorded outgoing actions connect the initial and goal frames.

## Success criterion

Let `delta_q` be the shortest wrapped angular difference for the shoulder and
wrist, and let `tip(q)` be the standard two-link forward kinematics with both
links of length 0.12 m.

```
success iff ||delta_q|| < 0.2 rad  AND  ||tip(goal_q) - tip(cur_q)|| < 0.05 m
```

Velocities do not affect success. Metrics report wrapped joint distance,
fingertip distance, velocity distance, and a wrapped full-state distance. These
thresholds are pinned by `tests/envs/test_dmc.py::TestSuccessCriterion`.

## Collection

The collector writes one HWC uint8 tensor per episode plus compact state/action
tensors and a manifest. Row `t` contains frame/state `t` and the outgoing action
that produces the next state. The manifest records the image geometry,
`action_repeat`, state layout, seed, and target-visibility convention. Progress
is appended to `collection_progress.jsonl`; training likewise writes
`metrics.train.jsonl` independently of W&B.

```bash
MUJOCO_GL=egl uv run --extra envs-dmc --extra train \
  python scripts/collect_dmc.py \
  --output "$DATASET_DIR/dmc/reacher_hard" \
  --episodes 3000 --steps 100 --workers 8
```

Use `MUJOCO_GL=osmesa` for CPU/headless collection. The output directory must
not already exist, and `manifest.json` is written only after every episode and
the low-dimensional tensors finish successfully.

## Matched temporal-straightening experiment

The project configs `dmc_reacher` and `dmc_reacher_straighten` reproduce the
headline DINOv2 patch-token comparison used for TwoRoom, PointMaze, and PushT:
20 epochs, batch 32, frameskip 5, a channel projector, and proprio enabled. The
baseline uses the reproduced protocol's `1e-6` encoder/projector learning rate;
the straightened arm uses `1e-5` and adds `aggcos` curvature at weight 0.1.

```bash
python projects/temporal-straightening/train.py --config-name=dmc_reacher
python projects/temporal-straightening/train.py --config-name=dmc_reacher_straighten
```

Evaluate each checkpoint with both published planning protocols and held-out
seeds 100, 101, and 102 (50 goals per seed):

```bash
python projects/temporal-straightening/plan.py --config-name=plan_gd \
  env=dmc_reacher_hard dataset=dmc_reacher_hard seed=100 ckpt_path=<checkpoint>
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  env=dmc_reacher_hard dataset=dmc_reacher_hard seed=100 ckpt_path=<checkpoint>
```

See the [reproduction guide](../../projects/temporal-straightening/reproduction.md#dm-control-reacher-baseline)
for the exact commands and measured baseline results.
