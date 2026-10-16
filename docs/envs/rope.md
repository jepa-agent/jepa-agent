# Rope manipulation (Newton, Franka FR3)

The rope env has a Franka FR3 arm push a deformable rope on a table, simulated
with [Newton](https://github.com/newton-physics/newton), behind the env
class `jepa_agent.envs.newton.rope.RopeAgentEnv`. One action is a whole push,
and one frame comes back per push.

The simulator is built on first use, so you can construct the env and score
stored states in a dataloader worker without Newton or a GPU, but stepping and
rendering need CUDA. Rollouts are not bitwise reproducible, so compare results
across seeds rather than single runs. States from a chain model do not
transfer to the cable model, so collect and replay a dataset under one
`rope_model`.

## Interface

| | |
|---|---|
| registry name | `newton_rope` (config group `env=newton_rope`) |
| requires | `jepa-agent[envs-rope]` and CUDA. The first run JIT-compiles Warp kernels and downloads the Franka URDF |
| state | `(rope_segments × 7,)` float32, each segment's pose `(px, py, pz, qx, qy, qz, qw)`. The default 12 segments give 84 dims. Restoring a state sets these poses directly |
| action | `(4,)` `[x_start, y_start, x_end, y_end]` in metres. One action is a whole approach, sweep and retract primitive, not a per-timestep command |
| observation | `visual` uint8 HWC at `image_size` (224²), raytraced headlessly by Warp with no GL context, so it works over SSH; `proprio` = `zeros(1)` placeholder |
| constructor knobs | `image_size`, `device`, `rope_model`, `settle_frames_on_reset`, `start_settle_frames`, and any `RopeSceneConfig` field |
| per-episode `reset` params | none |
| vectorization | no gymnasium surface, so `SyncVectorAgentEnv` only |

The `envs-rope` extra cannot be installed alongside `envs-metaworld`.
Meta-World pins `mujoco==3.3.0`, while `newton[sim]` needs `mujoco>=3.12`. The
two extras are declared in `[tool.uv] conflicts`, so `uv sync --all-extras`
must leave one of them out.

## Simulation

### Scene

The arm is the stock Franka FR3, simulated by MuJoCo inside Newton. A capsule
stick is welded to the hand past the closed fingers, because the task pushes
and never grasps. An inverse-kinematics solver moves the tool tip through the
waypoints of each push. The arm, the tool, the cameras and the push primitive
are not specific to the rope, so another object task on this arm can reuse
them from `envs/newton/`.

### Rope models

`rope_model` selects the backend. All three models split the rope into
`rope_segments` capsule bodies and share one state layout, metric and action
space.

| | `mujoco_chain` (default) | `xpbd_chain` | `vbd_cable` |
|---|---|---|---|
| structure | rigid links on hinges off a planar root | same articulation | Cosserat rod (`newton.Rod`) |
| solver | `SolverMuJoCo`, the same one running the arm | `SolverXPBD` + ADMM coupling | `SolverVBD` + ADMM coupling |
| rope DOF | 14 = 3 (root x, y, yaw) + 11 hinges | 14 | 44 |
| motion | strictly planar | strictly planar | full 3-D |
| relative cost/frame | **1.0** | 2.3 | ~2.3 |
| relative cost/frame, 16 worlds | **1.0** | 2.2 | — |

`mujoco_chain` gives the rope's articulation to the solver that already runs
the arm, so it needs no second solver and no coupling. The other two models
run a second solver, and an ADMM coupling loop resolves the contact between
it and the arm. Profiling puts almost the whole frame of a coupled model in
the ADMM loop, with the arm's own MuJoCo solve at 0%.
Removing the loop accounts for the full 2.3x, and the gain holds batched, at
2.2x for 16 worlds.

`xpbd_chain` runs the same articulation on a different solver, and it
produces a different trajectory distribution rather than the same one. From an
identical start and action, the two chains diverge by 28 mm in the median
after one push, against a nondeterminism floor of 0.5 mm. Both stay stable
over 8-push rollouts and remain exactly planar, so pin `rope_model` explicitly
when a result has to stay comparable.

The chains are the default because the task is planar, and out-of-plane
freedom adds nothing the task can express. Revolute joints also give real
bending stiffness and a cap on the bend angle, which a ball joint does not. Use the
cable when bend or twist must be physical, or for a task that lifts the rope.

### State interchange between models

The layout matches across models and the metric reads only positions, but the
orientation half of a segment pose means different things. The rod orients
the body along the rope, for example `[-0.10, 0.70, 0.10, 0.70]` for a
segment. A chain keeps the body axis-aligned and rotates only the capsule
shape, for example `[0, 0, 0.13, 0.99]`.

Restoring a chain-produced state into the cable puts every rod segment about
90° off its rest frame, and the rope leaves the table, by 4.6 m in one
measurement. The two chains share an articulation, so states do transfer
between them.

### Units and workspace

Units are SI metres, with z up.

| | |
|---|---|
| rope length | 0.26 m |
| segments | 12 capsule bodies |
| action box | x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34] |
| start clearance from rope | 0.035 m |
| sweep overshoot past rope | 0.13 m |

The box is the FR3's measured reach, x ≥ 0.32 and radius up to about 0.80 m.
Both spans must exceed the rope length plus a placement margin of 0.05 m at
each end, and a test pins this. A rope against the boundary can be approached from one
side only, so each push would drive it further out until no valid action
remained.

### Push primitive

One action becomes five tool-tip waypoints, tracked at `eef_speed`, followed
by a settle.

```
(x_start, y_start, hover_height)   travel in above the start
(x_start, y_start, push_height)    descend
(x_end,   y_end,   push_height)    sweep  <- the push
(x_end,   y_end,   hover_height)   retract
(home_x,  home_y,  home_z)         return home, wrist back to its home yaw
                                   + settle_frames, arm at home
```

The wrist yaws to `atan2(Δy, Δx)` so that the arm trails the sweep. Endpoints
outside the workspace are clamped, not rejected.

The random action sampler `sample_push_action` does not sample uniformly over
the box, because a uniform sweep almost never touches
the rope. It draws a start clear of the rope, aims at a random segment and
overshoots past it, so the tool travels through the rope.

### Arm return

The arm returns home at the end of every push, before the frame is taken.
The state vector holds the rope alone, so the rendered frame is a function of
the state only when the arm is in a fixed pose. Left where the sweep ends, the
arm would sit about 0.18 m from home with the wrist yawed along the sweep, and
about 9% of the 224² pixels would differ from the same rope seen with the arm
at home.

A world model would then see an arm pose it cannot predict, and the frame
would encode the previous action.

The return is the fifth leg of the path, at the same gated speed, and the
wrist turns back to its home yaw on the way. `settle_frames` is sized for the
arm, not the rope, because the joint controller lags the target, which is
already home by the end of the path. Tip error is 6.7 mm after 20 held frames, 1.3 mm
after 40 and 0.3 mm after 60. Six millimetres is about one observation pixel
and points along the push that just happened, while 0.3 mm does not, so
`settle_frames` is 60. The return costs about 85 frames, plus the 40 extra
settle frames.

## Success criterion

Success thresholds the symmetric Chamfer distance between the goal and current
rope point clouds, the mean nearest-neighbour distance in each direction,
summed over both directions.

```
success  <=>  chamfer_distance(goal_positions, state_positions) < 0.02 m
```

2 cm is 2.5 rope radii and about 8% of the rope length. The threshold is a
science constant, `SUCCESS_CHAMFER_M`, pinned by `TestSuccessCriterion`,
because success rates compare across runs only when the runs share it.

## Goals

The goal is not drawn into the observation. A goal is a rope state that the
env scores with Chamfer, and the agent sees it as a separate goal image. The
planner's task source renders that image by resetting the env to the goal
state and keeping the frame, and the rollout script shows it as the video's
third panel.

`sample_random_goal_state` moves the start rope rigidly, by a yaw drawn from
`U(0, 90°)` about its centroid plus an offset, and never re-simulates it, so a
goal is always achievable. Starts are straight, so a `random_state` goal is a
straight rope in a new place, and bent goals come from the task sources that
replay recorded trajectories.

## Usage

This command renders a rollout of random pushes.

```bash
uv run --extra envs-rope python scripts/render_rope_rollout.py --seed 3 --pushes 8
```

It writes a three-panel mp4 (scene, observation, goal) and an
observation-only mp4 to `outputs/rope/`. `--rope-model` selects the backend.

## Cost

The cost of a push is its frame count times the cost per frame, and the two
behave differently. Frames per push is a property of the config and
reproduces exactly, while cost per frame is a property of the machine and
does not.

| `mujoco_chain` (default) | `xpbd_chain` |
|---|---|
| ~338 frames/push | ~358 frames/push |

On one otherwise idle RTX 5090, a frame costs about 4 ms with `mujoco_chain`
and about 9 ms with `xpbd_chain`, so a push takes about 1.3 s and 3.2 s.
These absolute numbers are not guarantees, since the same measurement with two other jobs
on the GPU came out 2.3x higher for both models, while every ratio below held to within 10%. Compare ratios, and re-measure
absolute times on your own machine.

Of the 338 frames, about 125 are the return home and the extra settle it
needs, as described in Arm return, and the push itself takes about 213.

### Cost per frame

| | |
|---|---|
| **the coupling** | the dominant cost of the ADMM-coupled models only. The rope solver runs inside the loop, so frame ≈ `substeps × admm_iterations × (xpbd_iterations × 19µs + 0.25ms)`, and all three factors multiply. `vbd_cable` uses `vbd_iterations` in place of `xpbd_iterations`. `mujoco_chain` has no coupling, which gives it the full 2.3x |
| `substeps` | exactly linear |
| CUDA graph capture | already a **12.5×** win; `use_cuda_graph=False` costs 595 ms/frame instead of 48 |
| rendering | **free**: 0.65 ms per 224×224 frame, 0.03% of a push. Leave it on |
| the arm | **free**: `mujoco_iterations` 12→4 and `mujoco_ls_iterations` 50→5 both measure as 0% |
| `ik_iterations` | 1.6%, not worth touching |

The number of rope segments is not a useful lever. The chain rope has `3 + (rope_segments - 1)`
DOF, 14 at the default 12 segments. Under the ADMM models the cost per frame
was flat in `rope_segments`, identical from 4 to 96 bodies. The GPU is idle,
and the cost is kernel dispatch on 12-element arrays. Without the coupling, segment count matters again, but only weakly.

| segments | 4 | 6 | **12** | 24 | 48 |
|---|---|---|---|---|---|
| rope DOF | 6 | 8 | **14** | 26 | 50 |
| relative cost/frame (`mujoco_chain`) | 0.89 | 0.91 | **1.00** | 1.17 | 1.78 |

Dropping from 14 DOF to 6 saves 11% and halves the Chamfer point cloud, so the
DOF budget is better spent on fidelity. What remains is about 338 frames per
push times a fixed overhead per frame. The two real levers are therefore
batching and the number of frames per push.

### Batched worlds

The cost is dispatch-bound, so `RopeVectorAgentEnv` in
`envs/newton/rope/vector.py` puts N environments in one Newton model as N
worlds rather than in N processes. The registry and `env=newton_rope` do not
use it, so you construct it directly with `num_envs`. These numbers are for
`xpbd_chain`.

| worlds | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| relative cost/frame | 1.00 | 1.07 | 1.09 | 1.18 | 1.46 |
| cost **per env-push** | 1.00 | 0.19 | 0.10 | 0.056 | **0.036** |
| speedup | 1.0x | 5.1x | 9.9x | 17.9x | **28.1x** |

`mujoco_chain` batches too and stays 2.2x cheaper per frame than `xpbd_chain`
at 16 worlds, the same margin it has at one world, so the two speedups
compose.

64 worlds cost 1.46x the frame time of one world while doing 64x the work,
because contact work grows only linearly with the number of worlds.

Worlds are replicated without a spatial offset. They share coordinates, but
Newton keeps them in separate collision groups, and the raytracer renders each
one separately, so one camera pose serves all of them. A test asserts this
independence directly, because it is the property most likely to break
silently. Identical actions must give
identical worlds, and a world's outcome must not shift when its neighbours act
differently. Both hold to within 0.7 mm, the sim's own run-to-run noise.

A batched push runs to the frame count of the longest world while finished
worlds hold their pose, which wastes about 40% of the frames at large N.

### Solver budget

`admm_iterations` in `config.py` documents the measured trade-off between
speed and fidelity. A config with 2.4× more solver work than the default
still lands 9 mm away. About 1 cm is therefore the sim's own resolution, and
`SUCCESS_CHAMFER_M` is only twice that. These numbers size the trade-off but
do not certify the distribution of the dynamics. Re-check across many more
seeds before you collect a dataset at a cheaper budget.

### Tool speed

`travel_speed` and `contact_gate` let the tool move faster through empty air.
About 83% of a push's frames have the tool nowhere near the rope, moving at
4.2 mm/frame, and raising the speed there alone cuts frames by 2.3×.

The faster speed is off by default (`travel_speed == eef_speed`), because the
arm cannot track a faster target. Its PD lag is about 0.18 s × speed, so at 1 m/s
the tool trails by 17 cm. It then catches up and strikes the rope at several
times the intended contact speed, and that setting went non-finite on 2 of 3
identical runs. A lower speed alone does not fix this, because the tool must
also be back on its commanded target before it crosses the gate.

## Notes

### Reproducibility

- Rollouts are not bitwise reproducible. Identical actions from an identical
  restore differ by about 2-3 mm after one push and 0.1-0.4 m after three,
  because chaos amplifies GPU contact nondeterminism, so compare results
  statistically. State restore is exact, including for synthetic states, and
  tests pin this.
- XPBD and ADMM accumulate contact in a nondeterministic order, so two
  identical runs differ by 0.6 mm of Chamfer after one push. A marginally
  stable setting therefore fails at random, and a configuration that survives
  one 20-push run can go non-finite on the next.
- Single rollouts are noise, because end-to-end values span 0.18-0.91 across
  seeds at fixed settings. Tune on medians across seeds or not at all.
- `step` raises on a non-finite state rather than returning NaNs.
- With CUDA graph capture on, `substeps` must be even, because the captured
  graph swaps the state buffer at every substep.

### Bend stiffness and creep

- `chain_bend_stiffness` covers its whole useful range in under two orders of
  magnitude, and the two chain solvers disagree on it. MuJoCo needs about 3x
  the XPBD value, or the rope folds onto itself in 4 of 5 rollouts. The
  default is therefore set per model in `CHAIN_BEND_STIFFNESS`, whose
  docstring has the measured table. At 1e-2 the rope is effectively rigid
  under either solver. Check a setting against the straight-rope end-to-end
  reference (0.9167), not by eye.
- The rope creeps, because the hinge springs pull every hinge back toward
  straight and nothing on a flat table stops them.
  Over 120 parked frames the rope moves 1.48 mm at
  `chain_bend_stiffness=1e-3` and 4.34 mm at 1e-2. It moves 0.11 mm at zero
  stiffness or under heavy bend damping.
- Creep scales with the knob that makes the chain behave like a rope. The rope
  has shape memory by construction and relaxes toward straight rather than
  holding the shape it was pushed into. A world model therefore sees some
  dynamics that no action explains. Set `chain_bend_stiffness=0` for a rope
  with no shape memory and no creep, at the cost of its bending resistance.

## Provenance

- The task, the push primitive, the goal construction, the Chamfer metric and
  the action sampler come from DINO-WM `env/deformable_env` (MIT, Gaoyue Zhou
  et al.).
- The solver stack, the ADMM coupling, the IK and the contact material come
  from Newton's `example_mujoco_franka_vbd_cable_admm_solver` and
  `example_franka_cable_ik_pick_place` (Apache-2.0, The Newton Developers).
  Their cable settings mirror IsaacLab's `franka_cable_env_cfg`.
