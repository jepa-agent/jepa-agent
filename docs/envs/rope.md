# Rope manipulation (Newton, Franka FR3)

A Franka FR3 pushing a deformable rope on a table, behind
`jepa_agent.envs.newton.rope.RopeAgentEnv`, simulated with
[Newton](https://github.com/newton-physics/newton).

The sim is built lazily, so the wrapper can be constructed — and its pure
`evaluate` called from a dataloader worker — without Newton or a GPU. Stepping
and rendering need CUDA.

| | |
|---|---|
| registry name | `newton_rope` (config group `env=newton_rope`) |
| requires | `jepa-agent[envs-rope]` + CUDA (first run JIT-compiles Warp kernels and downloads the Franka URDF). **Cannot be installed alongside `envs-metaworld`** — metaworld pins `mujoco==3.3.0`, `newton[sim]` needs `>=3.12`; declared in `[tool.uv] conflicts`, so `uv sync --all-extras` must drop one |
| state | `(rope_segments × 7,)` float32 — each segment's pose `(px, py, pz, qx, qy, qz, qw)`. Default 12 segments → 84 dims. Exactly Newton's `body_q` rows, so restore is an assignment |
| action | `(4,)` `[x_start, y_start, x_end, y_end]` metres. **One action is a whole approach–sweep–retract primitive**, not a per-timestep command |
| observation | `visual` uint8 HWC at `image_size` (224²), raytraced headlessly by Warp (`SensorTiledCamera` — no GL context, works over SSH); `proprio` = `zeros(1)` placeholder |
| knobs | `image_size`, `device`, `rope_model`, `settle_frames_on_reset`, `start_settle_frames`, plus any `RopeSceneConfig` field |
| per-episode `reset` params | none |
| vectorization | no gymnasium surface → `SyncVectorAgentEnv` only |

## Scene

Stock Franka FR3 (`fr3_franka_hand.urdf`) on `SolverMuJoCo`, with a capsule
**stick** welded to the hand past the closed fingers: the task pushes and never
grasps. Tool-tip waypoints are tracked by `newton.ik.IKSolver` on a Franka-only
model.

The arm, the tool, the solvers, the IK, the cameras and the push primitive are
`envs/newton/` — `NewtonScene` plus `franka.py` — and are not rope-specific. The
rope is one object plugged into that through four hooks (`_emit_object`,
`_object_solver`, `_register_object_attributes`, `_mujoco_budget_per_world`), so
the next task on this arm reuses the plumbing instead of copying it.

Under the default `mujoco_chain` there is **one solver and no coupling**. The
other two rope models run a second solver, which `SolverCoupledADMM` bridges to
the arm by resolving robot–rope contact from the model's own collision pairs
(the `CollisionPipeline` is therefore unfiltered).

## Rope models

`rope_model` selects the backend. All three discretize the rope into
`rope_segments` capsule bodies and share one state *layout*, metric and action
space — but see the interchange warning below.

| | `mujoco_chain` (default) | `xpbd_chain` | `vbd_cable` |
|---|---|---|---|
| structure | rigid links on hinges off a planar root | *(same articulation)* | Cosserat rod (`newton.Rod`) |
| solver | `SolverMuJoCo`, the same one running the arm | `SolverXPBD` + ADMM coupling | `SolverVBD` + ADMM coupling |
| rope DOF | 14 = 3 (root x, y, yaw) + 11 hinges | 14 | 44 |
| motion | strictly planar | strictly planar | full 3-D |
| relative cost/frame | **1.0** | 2.3 | ~2.3 |
| relative cost/frame, 16 worlds | **1.0** | 2.2 | — |

`mujoco_chain` hands the rope's articulation to the solver already running the
arm, so there is **no second solver and no coupling at all**. Profiling put
almost the entire frame in the ADMM loop with the arm's own MuJoCo solve at 0%
("Cost" below), so deleting the loop is the whole 2.3x — and it holds batched
(2.2x at 16 worlds).

`xpbd_chain` is the same articulation on a different solver, kept because it is
what the env was first characterised on. It is a genuinely different trajectory
distribution, not a reimplementation: 28 mm median divergence after one push from
an identical start and action, against a 0.5 mm nondeterminism floor. Both are
stable over 8-push rollouts and stay exactly planar, so pin `rope_model`
explicitly when a result has to stay comparable.

The chains are the sensible default over the cable because the task is planar:
out-of-plane freedom represents nothing it can express, and revolute joints
expose real bending stiffness and a bend-angle cap that a ball joint does not.
Reach for the cable when bend or twist must be physical, or for a task that
lifts the rope.

### States are not interchangeable between models

The layout matches, and the metric reads only positions, but **the orientation
half means different things**: the rod orients the *body* along the rope
(`[-0.10, 0.70, 0.10, 0.70]` for a segment), while a chain keeps the body
axis-aligned and rotates only the *capsule shape* (`[0, 0, 0.13, 0.99]`).
Restoring a chain-produced state into the cable puts every rod segment ~90° off
its rest frame, and it leaves the table — measured 4.6 m. The two chains share an
articulation, so states do transfer between those.

Collect and replay a dataset under one `rope_model`.

## Units

SI metres, z-up.

| | |
|---|---|
| rope length | 0.26 m |
| segments | 12 capsule bodies |
| action box | x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34] |
| start clearance from rope | 0.035 m |
| sweep overshoot past rope | 0.13 m |

The box is the FR3's measured reach (x ≥ 0.32, radius ≤ ~0.80 m). Both spans must
exceed `rope_length` + `ROPE_PLACEMENT_MARGIN` at each end (pinned by a test): a
rope against the boundary can only be approached from one side, so every push
drives it further out until no valid action exists.

## Action semantics

One action becomes five tool-tip waypoints tracked at `eef_speed`, then a settle:

```
(x_start, y_start, hover_height)   travel in above the start
(x_start, y_start, push_height)    descend
(x_end,   y_end,   push_height)    sweep  <- the push
(x_end,   y_end,   hover_height)   retract
(home_x,  home_y,  home_z)         return home, wrist back to its home yaw
                                   + settle_frames, arm at home
```

The wrist yaws to `atan2(Δy, Δx)` so the arm trails the sweep. Endpoints outside
the workspace are clamped, not rejected.

### Re-homing

**The arm returns home at the end of every push, before the frame is taken.**

The action is a push primitive and the arm is its *mechanism*, not part of the
episode state. The state vector is the rope alone, so if the arm were left
wherever the sweep ended, the rendered frame would not be a function of the
state: a world model would see an arm pose it cannot predict, and the frame would
encode the previous action. It used to be left there — ~0.18 m from home, wrist
yawed along the sweep, and ~9% of the 224² pixels differing from the same rope
observed with the arm homed.

The return is the fifth leg of the path, traced at the same gated speed, and the
wrist goes back to its home yaw over it. `settle_frames` is then sized by the
*arm*, not the rope: the IK target is home by the end of the path but the joint
controller lags it, leaving 6.7 mm of tip error after 20 held frames, 1.3 mm
after 40, 0.3 mm after 60. Six millimetres is about one observation pixel and it
points along the push that just happened; 0.3 mm does not. Hence 60.

It costs frames — the return is ~85 of them, plus the 40 extra settle frames —
which is the price of the frame being a function of the state.

`sample_push_action` (pure, `rope/state.py`) is deliberately **not** uniform over the
box — a uniform sweep almost never touches the rope. It draws a start clear of the
rope, aims at a random segment, and overshoots past it, so the tool travels
*through* the rope.

## Success criterion

Symmetric Chamfer distance between goal and current rope point clouds (mean
nearest-neighbour distance in both directions, summed):

```
success  <=>  chamfer_distance(goal_positions, state_positions) < 0.02 m
```

2 cm is ~3 rope radii and 5% of the rope length. Like every success constant here
it is a science constant (`SUCCESS_CHAMFER_M`, pinned by `TestSuccessCriterion`);
success rates only compare across runs sharing it.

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
  magnitude, and the two chain solvers disagree on it** — MuJoCo needs ~3x
  XPBD's, or the rope folds onto itself in 4 of 5 rollouts. It therefore
  defaults per model (`CHAIN_BEND_STIFFNESS`); see its docstring for the measured
  table. At 1e-2 the rope is effectively rigid either way. Check against the
  straight-rope end-to-end reference (0.9167), not by eye.
- **Single rollouts are noise.** End-to-end values span 0.18–0.91 across seeds at
  fixed settings. Tune on medians across seeds or not at all.
- **The rope creeps**, and it is the hinge springs un-bending it. `chain_bend_*`
  pulls every hinge back towards straight, and on a flat table nothing arrests
  that: measured over 120 parked frames, 1.48 mm at `chain_bend_stiffness=1e-3`,
  4.34 mm at 1e-2, and 0.11 mm either at zero stiffness or under heavy bend
  damping. So it scales with exactly the knob that makes the chain rope-like, and
  the rope has shape memory by construction — it relaxes towards straight rather
  than holding what it was pushed into. A world model therefore sees some
  dynamics no action explains. Set `chain_bend_stiffness=0` for a rope with no
  shape memory and no creep; you lose the bending resistance with it.
- `step` raises on a non-finite state rather than returning NaNs.
- `substeps` must stay even (CUDA graph capture swaps the state buffer per
  substep).
- **The sim is not bit-reproducible.** XPBD and ADMM accumulate contact with
  atomics, so two identical runs differ — by 0.6 mm of Chamfer after one push.
  Small, but it means a marginally-stable setting fails *stochastically*: a
  configuration that survives one 20-push run can go non-finite on the next.

## Cost

A push is **frames × per-frame cost**, and the two are worth keeping apart:
frames per push is a property of the config and reproduces exactly, per-frame
cost is a property of the machine and does not.

| `mujoco_chain` (default) | `xpbd_chain` |
|---|---|
| ~338 frames/push | ~358 frames/push |

Per-frame cost on one otherwise-idle RTX 5090 is ~4 ms (`mujoco_chain`) and
~9 ms (`xpbd_chain`), so ~1.3 s and ~3.2 s per push. Do not treat those as
guarantees — the same measurement with two other jobs on the GPU came out 2.3x
higher for both, while every *ratio* below held to within 10%. **Compare ratios,
re-measure absolutes.**

Of those 338 frames, ~125 are the return home and the extra settle it needs
("Re-homing"); the push itself is ~213. That is what the frame being a function
of the rope state costs.

Where the per-frame cost goes, and what is worth touching:

| | |
|---|---|
| **the coupling** | the dominant cost *of the ADMM-coupled models only*. The rope solver runs *inside* the loop, so frame ≈ `substeps × admm_iterations × (xpbd_iterations × 19µs + 0.25ms)` — all three multiply. `mujoco_chain` has no coupling at all, which is its whole 2.3x |
| `substeps` | exactly linear |
| CUDA graph capture | already a **12.5×** win; `use_cuda_graph=False` costs 595 ms/frame instead of 48 |
| rendering | **free** — 0.65 ms per 224×224 frame, 0.03% of a push. Do not bother disabling it |
| the arm | **free** — `mujoco_iterations` 12→4 and `mujoco_ls_iterations` 50→5 both measure as 0% |
| `ik_iterations` | 1.6%, not worth touching |

**Rope DOF is not a useful lever.** The rope is `3 + (rope_segments - 1)` DOF —
14 at the default 12 segments. Under the ADMM models cost was exactly flat in
`rope_segments` (4 to 96 bodies identical per frame): the GPU is idle and this is
kernel *dispatch* cost on 12-element arrays. Removing the coupling made segment
count matter again, but only weakly:

| segments | 4 | 6 | **12** | 24 | 48 |
|---|---|---|---|---|---|
| rope DOF | 6 | 8 | **14** | 26 | 50 |
| relative cost/frame (`mujoco_chain`) | 0.89 | 0.91 | **1.00** | 1.17 | 1.78 |

Dropping 14 DOF to 6 saves 11% and halves the Chamfer point cloud, so the DOF
budget is still better spent on fidelity. What is left is ~338 frames per push
times a fixed per-frame overhead, which is why the two real levers are batching
(below) and frames per push ("Tool speed").

### Batching is the way to scale this env

Dispatch-bound cost is why `RopeVectorAgentEnv` (`envs/newton/rope/vector.py`) puts N
environments in **one** Newton model as N worlds, rather than in N processes.
Measured on `xpbd_chain`:

| worlds | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| relative cost/frame | 1.00 | 1.07 | 1.09 | 1.18 | 1.46 |
| cost **per env-push** | 1.00 | 0.19 | 0.10 | 0.056 | **0.036** |
| speedup | 1.0x | 5.1x | 9.9x | 17.9x | **28.1x** |

`mujoco_chain` batches too and stays ahead — 2.2x cheaper per frame than
`xpbd_chain` at 16 worlds, the same margin it has at one. The two speedups
compose.

64 worlds cost 1.46x one world's frame time while doing 64x the work. Contact
pairs stay exactly linear (309 per world), because Newton generates them within
worlds — which is what makes the unfiltered `CollisionPipeline` that the ADMM
coupling needs safe at scale.

Worlds are replicated **without spatial offset**: they share coordinates, Newton
keeps them in separate collision groups, and the raytracer renders each
separately, so one camera pose serves all. That independence is the property
most likely to break silently, so it is asserted directly
(`tests/envs/test_rope_vector.py`): identical actions must give identical worlds,
and a world's outcome must not shift when its neighbours act differently. Both
hold to within 0.7 mm — the sim's own run-to-run noise.

A batched push runs to the *longest* world's frame count while finished worlds
hold their pose, which wastes ~40% at large N. Giving every world the same frame
budget and scaling its clear-of-rope speed to fit would recover most of it.

See `admm_iterations` in `config.py` for the measured speed/fidelity table. The
short version: a config with **2.4× more** solver work than the default still
lands 9 mm away, so ~1 cm is this sim's own resolution and `SUCCESS_CHAMFER_M` is
only twice it. Those numbers size the trade-off; they do not certify the dynamics
*distribution*, so re-check across many more seeds before collecting a dataset at
a cheaper budget.

### Tool speed, and why it is not a free win

`travel_speed` / `contact_gate` exist to skip the empty air: ~83% of a push's
frames have the tool nowhere near the rope, moving at 4.2 mm/frame, and raising
the speed only there cuts frames 2.3×. It is **off by default** (`travel_speed ==
eef_speed`), because the arm cannot track a faster target — its PD lag is
~0.18 s × speed, so at 1 m/s the tool trails by 17 cm, then catches up and
strikes the rope at several times the intended contact speed. That went
non-finite on 2 of 3 identical runs. Making this usable needs the tool re-synced
to its commanded target before the gate is crossed (`tool_tip()` costs 0.06 ms,
so a per-frame check is affordable), not merely a lower number.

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
