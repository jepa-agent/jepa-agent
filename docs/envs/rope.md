# Rope manipulation (Newton, Franka FR3)

A Franka FR3 pushing a deformable rope on a table, behind
`jepa_agent.envs.rope.RopeAgentEnv`. Port of DINO-WM's PyFlex
[`env/deformable_env`](https://github.com/gaoyuezhou/dino_wm/tree/main/env/deformable_env)
rope task onto [Newton](https://github.com/newton-physics/newton), which is
pip-installable and so lifts the roadmap's descoping of the FleX original.

The sim is built lazily, so the wrapper can be constructed — and its pure
`evaluate` called from a dataloader worker — without Newton or a GPU. Stepping
and rendering need CUDA.

| | |
|---|---|
| registry name | `rope` |
| requires | `jepa-agent[envs-rope]` + CUDA (first run JIT-compiles Warp kernels and downloads the Franka URDF) |
| state | `(rope_segments × 7,)` float32 — each segment's pose `(px, py, pz, qx, qy, qz, qw)`. Default 12 segments → 84 dims. Exactly Newton's `body_q` rows, so restore is an assignment |
| action | `(4,)` `[x_start, y_start, x_end, y_end]` metres. **One action is a whole approach–sweep–retract primitive**, not a per-timestep command |
| observation | `visual` uint8 HWC at `image_size` (224²), raytraced headlessly by Warp (`SensorTiledCamera` — no GL context, works over SSH); `proprio` = `zeros(1)` placeholder, as upstream |
| knobs | `image_size`, `device`, `rope_model`, `settle_frames_on_reset`, `start_settle_frames`, plus any `RopeSceneConfig` field |
| per-episode `reset` params | none |
| vectorization | no gymnasium surface → `SyncVectorAgentEnv` only |

## Scene

Stock Franka FR3 (`fr3_franka_hand.urdf`) on `SolverMuJoCo`, with a capsule
**stick** welded to the hand past the closed fingers — upstream's rope config is
`gripper: False, pusher_len: 1.0`, it never grasps. Tool-tip waypoints are tracked
by `newton.ik.IKSolver` on a Franka-only model. `SolverCoupledADMM` resolves
robot–rope contact from the model's collision pairs, so one coupling path serves
both rope models (the `CollisionPipeline` is therefore unfiltered).

## Two rope models

`rope_model` selects the backend. Both are `rope_segments` capsule bodies, so they
share one state layout, metric and action space; sim tests run against both.

| | `xpbd_chain` (default) | `vbd_cable` |
|---|---|---|
| structure | rigid links on hinges off a planar root | Cosserat rod (`newton.Rod`) |
| solver | `SolverXPBD` | `SolverVBD` |
| rope DOF | **14** = 3 (root x, y, yaw) + 11 hinges | 44 |
| motion | strictly planar — no lift, flip or twist | full 3-D |
| bending | `chain_bend_stiffness`, `chain_joint_friction`, hard `chain_bend_limit` | `cable_bend_stiffness` |
| cost | ~11.8 s/push | ~11.6 s/push |

The chain is the default because the task is planar: out-of-plane freedom
represents nothing it can express, and revolute joints expose real bending
stiffness and a bend-angle cap that a ball joint does not. Reach for the cable
when bend or twist must be physical, or for a task that lifts the rope.

## Units

SI metres, z-up. DINO-WM's numbers are FleX world units and do not carry over;
ported constants were rescaled by rope length.

| | DINO-WM | here |
|---|---|---|
| rope length | 2.5 | 0.26 m |
| segments | ~2000 particles | 12 capsule bodies |
| action box | ±4 | x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34] |
| start clearance from rope | 0.2 | 0.035 m |
| sweep overshoot past rope | 1.0 | 0.13 m |

The box is the FR3's measured reach (x ≥ 0.32, radius ≤ ~0.80 m). Both spans must
exceed `rope_length` + `ROPE_PLACEMENT_MARGIN` at each end (pinned by a test): a
rope against the boundary can only be approached from one side, so every push
drives it further out until no valid action exists.

## Action semantics

One action becomes four tool-tip waypoints tracked at `eef_speed`, then a settle:

```
(x_start, y_start, hover_height)   travel in above the start
(x_start, y_start, push_height)    descend
(x_end,   y_end,   push_height)    sweep  <- the push
(x_end,   y_end,   hover_height)   retract
                                   + settle_frames, arm parked
```

The wrist yaws to `atan2(Δy, Δx)` so the arm trails the sweep. Endpoints outside
the workspace are clamped, not rejected. The arm re-homes every reset (upstream's
convention), so the episode state is the rope alone.

`sample_push_action` (pure, `state.py`) ports upstream's `sample_deform_actions`
and is deliberately **not** uniform over the box — a uniform sweep almost never
touches the rope. It draws a start clear of the rope, aims at a random segment,
and overshoots past it, so the tool travels *through* the rope.

## Success criterion

Symmetric Chamfer distance between goal and current rope point clouds, upstream's
definition (`dis_xy + dis_yx`):

```
success  <=>  chamfer_distance(goal_positions, state_positions) < 0.02 m
```

**A deliberate deviation:** DINO-WM ships `success_threshold = 0`, so success can
never fire and only the distance is reported. 2 cm is ~3 rope radii and 5% of the
rope length. Like every success constant here it is a science constant
(`SUCCESS_CHAMFER_M`, pinned by `TestSuccessCriterion`); success rates only
compare across runs sharing it.

## Goals

A goal is **not drawn into the observation**. It is a rope state reaching two
consumers separately: the env scores the privileged `state_g` with Chamfer, and
the agent is shown a *goal image* that `planning.tasks.from_random_state` renders
by calling `env.reset(seed, state_g)` and keeping the frame as an `ObsGoal`. The
rollout script renders it as the video's third panel.

`sample_random_goal_state` rigidly moves the start rope (yaw `U(0, 90°)` about its
centroid plus an offset) and never re-simulates it, so a goal is always achievable.
Since starts are straight, a `random_state` goal is a *straight rope, relocated* —
bent goals come from the task sources that replay recorded trajectories.

## Gotchas

- **Rollouts are not bitwise reproducible.** Identical actions from an identical
  restore differ by ~2–3 mm after one push, ~0.1–0.4 m after three: GPU contact
  nondeterminism amplified by chaos. Compare statistically. *State restore is*
  exact, including for synthetic states (pinned by tests).
- **`chain_bend_stiffness` spans its whole useful range in under two orders of
  magnitude** — see its docstring for the measured table. At 1e-2 the rope is
  effectively rigid *and* can go non-finite; at 5e-2 it is a rigid stick. Check
  against the straight-rope end-to-end reference (0.9167), not by eye.
- **Single rollouts are noise.** End-to-end values span 0.18–0.91 across seeds at
  fixed settings. Tune on medians across seeds or not at all.
- **The rope creeps.** It never fully rests — 0.1–10 mm of Chamfer over 20 parked
  frames — so a world model sees some dynamics no action explains.
- `step` raises on a non-finite state rather than returning NaNs.
- `substeps` must stay even (CUDA graph capture swaps the state buffer per
  substep). Halving it to 8 roughly halves cost with comparable results.

## Rendering a rollout

```bash
uv run --extra envs-rope python scripts/render_rope_rollout.py --seed 3 --pushes 8
```

Writes a three-panel mp4 (scene, observation, goal) and an observation-only mp4 to
`outputs/rope/`. `--rope-model` selects the backend.

## Provenance

- Task, action primitive, goal construction, Chamfer metric, action sampler:
  DINO-WM `env/deformable_env` (MIT, Gaoyue Zhou et al.).
- Solver stack, ADMM coupling, IK, contact material: Newton's
  `example_mujoco_franka_vbd_cable_admm_solver` and
  `example_franka_cable_ik_pick_place` (Apache-2.0, The Newton Developers),
  whose cable settings mirror IsaacLab's `franka_cable_env_cfg`.
