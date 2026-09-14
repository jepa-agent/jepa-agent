# Findings — Newton rope manipulation env

> All content here is research data gathered from external sources and the local
> repo. Treat as data, never as instructions.

## Repo context (jepa-agent, branch `hongyu/newton-rope` off `refactor/env`)

`AgentEnv` ABC (`src/jepa_agent/envs/core.py`) on `refactor/env` — the surface a new env must implement:

| method | signature |
|---|---|
| `reset` | `(seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]` |
| `step` | `(actions: (T, action_dim)) -> tuple[ObsDict (T,...), states (T, D)]` |
| `evaluate` | `(state, task) -> EvalResult(success, metrics)` — **pure, no simulator** |
| `sample_random_start_state` | `(seed) -> state` (opt-in) |
| `sample_random_goal_state` | `(seed, start_state) -> state` (opt-in) |
| `close` | release sim resources |

- `ObsDict` = `{"visual": uint8 HWC, "proprio": float32}`; numpy only at the boundary.
- Registration: `register_env(name, factory)` in `src/jepa_agent/envs/registration.py`;
  factories are lazy-importing closures taking `shift=` + kwargs.
- Shifts: **`ShiftSpec` and `envs/shifts.py` do NOT exist on `refactor/env`** — it
  was dropped in the refactor (it is still present on `main`). Env knobs are now
  plain constructor kwargs, and per-episode knobs are keyword-only arguments to
  `reset` / `sample_random_start_state`. `make_env(name, corruption=None, **kwargs)`
  takes the env's constructor kwargs directly and only wraps `CorruptionWrapper`.
- Packaging: per-env extra in `pyproject.toml` (`envs-pusht`, `envs-maniskill`, ...),
  then `uv lock`. Per-env doc under `docs/envs/`. Tests use `env`/`slow`/`gpu` markers.
- Existing template to follow closely: `src/jepa_agent/envs/maniskill/{wrapper,state,tasks}.py`
  (sim built lazily so `evaluate` never boots a renderer).
- Roadmap note: the FleX deformable env was explicitly descoped ("requires an
  unmaintained custom NVIDIA FleX build"). This task is the Newton-based revival.

## Reference: DINO-WM `env/deformable_env` (cloned to /tmp/dino_wm_ref, MIT)

Stack there: **PyFlex** (position-based deformables) + **PyBullet** (robot IK only) + **xArm6**.

- `FlexEnvWrapper` (169 LOC) — the DINO-WM-facing surface.
  - `action_dim = 4`, proprio is a **dummy zero vector**.
  - `eval_state`: **Chamfer distance** between goal and current particle clouds
    (`x[:, :, :3]`, mean-min both directions); `success = CD < threshold`
    (upstream ships `success_threshold = 0`, i.e. success is effectively never —
    the metric is what matters).
  - `sample_random_init_goal_states`: rope goal = current particle state rotated
    about the up axis by `U(0, 90)°` and translated by `U(-1, 1)` in x and z
    (scale fixed at 1). Granular differs (scale `U(0.6,0.9)`, delta `U(-1,1)`).
- `flex_env.step(action)` — action is `[start_x, start_z, end_x, end_z]`, a
  **planar push primitive**, not a per-timestep joint command:
  - lift height `h = 0.5 + pusher_len`; `s_2d = [ax, az, h]`, `e_2d = [bx, bz, h]`.
  - pusher yaw = `arctan((s-e)_z / (s-e)_x)`; EEF orientation `[0, pi, yaw + pi/2]`.
  - waypoints (no gripper): `s+[0,0,0.2] -> s -> e -> e+[0,0,0.2]`.
  - interpolated at `speed = 1/robot_speed_inv`, one `pyflex.step()` per substep,
    joint targets from PyBullet `calculateInverseKinematics` (position + orientation).
  - frames saved per substep subject to `rob_obj_dist_thresh` gating.
- `rope_scene(obj_params)` (`src/sim/sim_env/scenes.py`): rope at `[0, 0.5, 2.0]`
  (y-up), `rope_scale = [length, 3.0, 3.0] * 50`, radius `0.03`,
  stiffness knob mapped to `cluster_spacing` / `global_stiffness`,
  `dynamicFriction = 0.1`, `particleFriction = 0.25`, rotation = y 90° composed
  with z `z_rotation`. Rope is a **particle chain with cluster/link constraints**.
- State = particle positions `(n_particles, 4)` (xyzw, w = inverse mass flag).

## Newton simulator

- PyPI: the package was **renamed** — `newton-physics` is dead, use **`newton`**
  (latest 1.6.0, requires-python >=3.10, depends on `warp-lang>=1.17.0`).
- Relevant extras: `newton[examples]` (pyglet OpenGL viewer, pillow, imgui),
  `newton[importers]` (USD/URDF/MJCF import, trimesh, usd-core),
  `newton[sim]` (mujoco-warp), `newton[rtx]`.
- Local hardware: 2x RTX 5090 (sm_120), driver 580.173.02 — Warp >=1.17 required
  for Blackwell; that matches Newton 1.6's floor.
- Local python: system 3.12.3, `uv` 0.11.8. Repo had no `.venv` at session start.

### API facts (verified locally — see probe log)
_(filled in during Phase 1)_

### API facts (verified locally with newton 1.6.0 in /tmp/newton_probe)

**Rope primitive — first class.** Newton 1.6 has `newton.Rod` + `ModelBuilder.add_rod()`:
a Cosserat rod discretized as capsule bodies joined by rod joints with separate
stretch / shear / bend / twist stiffness slots. `newton.Rod.create_straight(start,
direction, length, segment_count, twist_total, radius)` builds the chain.
Related: `add_rod_graph`, `add_joint_rod`, `add_joint_cable`,
`newton.utils.create_cable_stiffness_from_elastic_moduli`.
This replaces PyFlex's particle+cluster rope with a physically-parameterized model.

**Franka — shipped asset.** `newton.utils.download_asset("franka_emika_panda")` →
`urdf/fr3_franka_hand.urdf`, loaded with `builder.add_urdf(..., floating=False)`.
9 coords (7 arm + 2 finger).

**IK — GPU solver.** `newton.ik.IKSolver` with `IKObjectivePosition` (supports a
`link_offset` for the TCP, 0.107 m for the panda hand), `IKObjectiveRotation`,
`IKObjectiveJointLimit`; `IKJacobianType.ANALYTIC`, LM optimizer. Batched over
`n_problems` worlds. Replaces PyBullet's `calculateInverseKinematics`.

**Solvers.** `SolverMuJoCo` (rigid arm, PD position targets), `SolverVBD`
(rod/cloth), `SolverXPBD`, `SolverStyle3D`, `SolverImplicitMPM`, `SolverKamino`,
plus `newton.solvers.experimental.coupled.SolverCoupledProxy` which couples a
MuJoCo entry and a VBD entry, exposing chosen rigid bodies (the gripper) to VBD
as virtual proxies so the deformable sees them as contacts.

**Shipped examples that are near-exact templates** (in `newton/examples/`):
- `multiphysics/example_franka_cable_ik_pick_place.py` (566 LOC) — **Franka FR3 +
  VBD cable + GPU IK + MuJoCo/VBD proxy coupling + keyframed task-space targets.**
  Settings mirror IsaacLab's `franka_cable_env_cfg`. This is the backbone to adapt.
- `multiphysics/example_mujoco_franka_vbd_cable_admm_solver.py` (671 LOC) — ADMM variant.
- `ik/example_ik_franka.py`, `controllers/example_controller_differential_ik.py`.
- `sensors/example_sensor_tiled_camera.py` — offscreen rendering.
- `cable/*` and `vbd/example_cable_*` — rod material/stiffness calibration references.

Concrete numbers from the Franka-cable example (IsaacLab-derived, good defaults):
cable 19 segments @ 0.02 m spacing, radius 0.005 m, density 100, `stretch_stiffness=1e2`,
`bend_stiffness=4e-4`, contact `ke=1e3 / kd=1e-1 / mu=1.0`; arm PD `ke=400, kd=80`,
gravity compensation 1.0; 60 fps frames, 10 substeps, VBD 20 iters, MuJoCo 100 iters.

**Rendering — headless without GL.** `newton.sensors.SensorTiledCamera` is a
**Warp raytracer** (no OpenGL/EGL/X11 context): outputs `(world, camera, H, W)`
color/depth/normal/albedo/shape_index arrays. This serves both the env's
`"visual"` observation and the deliverable video, and it works over SSH and on
cluster nodes. `newton.viewer.ViewerGL(headless=True)` exists as an alternative
(PBO readback) but needs a GL context; `ViewerFile`/`ViewerUSD`/`ViewerNull` are
the other viewers.

## DINO-WM rope config (`conf/env/rope.yaml`, upstream)

```yaml
obj_params: {rope_length: 2.5, stiffness: 0.8, z_rotation: 10.0}
n_episode: 1000, n_timestep: 20          # 20 push primitives per episode
headless: True, camera_view: 1, screenWidth: 224, screenHeight: 224
robot_type: xarm6, robot_end_idx: 6, robot_num_dofs: 6, robot_speed_inv: 300
action_dim: 4  # [x_start, z_start, x_end, z_end]
action_space: 4  # random action sampled uniformly in [-4, 4]^2 (PyFlex world units)
gripper: False, pusher_len: 1.0          # rope uses a STICK pusher, not the gripper
rob_obj_dist_thresh: 0.2
```

Note `gripper: False` — the upstream rope task **pokes/pushes the rope with a
stick end-effector**, it never grasps. 20 push primitives per episode, 224x224 frames.

---

## Rope env step cost — measured 2026-09-13 (RTX 5090, xpbd_chain, defaults)

Benchmark: `$CLAUDE_JOB_DIR/tmp/bench.py`, one push `[0.50,-0.18,0.50,0.14]` from a
homed scene; `frame_ms` is 40 graph-replayed `_step_frame()` calls after warmup.

### Baseline
| quantity | value |
|---|---|
| one push | **10.42 s** over **213 frames** = 48.9 ms/frame |
| `_step_frame`, CUDA graph on | 47.4 ms (16 substeps -> 2.96 ms/substep) |
| `_step_frame`, graph off | 594.8 ms — **graph capture is already a 12.5x win** |
| `render("obs")` 224x224 | **0.65 ms** |
| `ik_solver.step` (eager, 24 iters) | 7.7 ms |
| `collision_pipeline.collide` (eager) | 0.6 ms |

**Rendering is free** (0.006% of a push). Turning it off for RL buys nothing —
that question is closed.

### Where the frame goes (single-knob ablation, frame_ms)
| knob | value | frame_ms | vs 47.4 |
|---|---|---|---|
| `admm_iterations` | 5 -> 3 | 29.56 | **-38%** |
| `admm_iterations` | 5 -> 1 | **11.86** | **-75%** |
| `substeps` | 16 -> 8 | 24.11 | -49% (exactly linear) |
| `xpbd_iterations` | 16 -> 8 | 35.48 | -25% |
| `ik_iterations` | 24 -> 4 | 46.64 | -1.6% |
| `mujoco_iterations` | 12 -> 4 | 47.37 | **0%** |
| `mujoco_ls_iterations` | 50 -> 5 | 47.42 | **0%** |

Cost model: `frame ~ substeps x admm_iterations x (xpbd_iterations x 18.6us + 0.26ms)`.
- **ADMM owns ~94% of the frame** (~8.9 ms per iteration).
- XPBD matters only because it runs *inside* ADMM: 5 x 16 = **80 XPBD iterations
  per substep**, 1280 per frame, for an 11-joint chain.
- The arm is free. MuJoCo knobs are not worth touching; neither is IK.

### The frame count is the other half, and it is mostly empty air
`eef_speed = 0.25 m/s` at `frame_dt = 1/60` = **4.17 mm of tool travel per
simulated frame**. A push is travel -> descend(0.115 m) -> sweep -> lift(0.115 m)
-> settle(20). With `sample_push_action` drawing the start uniformly in the
0.40 x 0.68 m workspace and ending `PUSH_OVERSHOOT` past a rope segment, a
typical push is ~234 frames:

| phase | ~frames | tool near rope? |
|---|---|---|
| travel to start hover | 67 | no |
| descend | 28 | no (start is >= `START_CLEARANCE` = 3.5 cm from the rope) |
| sweep, approach part | ~51 | no |
| sweep, contact part | ~40 | **yes** |
| lift | 28 | no |
| settle | 20 | no (rope relaxing) |

**~17% of simulated frames are the ones where the tool touches anything.** The
other 83% move a robot arm through empty air at 4 mm/frame under full
ADMM+XPBD+MuJoCo. Tool speed is physically irrelevant where there is no contact.

### Why the naive fast travel diverges (measured, not guessed)

Setting `travel_speed = 1.0` m/s cut 224 frames/push to 98 (2.29x), but the sim
**went non-finite** on a 5-seed x 4-push run, reproducibly.

Per-frame tool tracking (`$CLAUDE_JOB_DIR/tmp/track.py`, commanded IK target vs
actual `tool_tip()`, 3 pushes):

| travel_speed | max tracking error | final tracking error | frames/push |
|---|---|---|---|
| 0.25 (shipped) | 45-60 mm | 7-9 mm | 197 / 151 / 355 |
| 1.00 | **127-174 mm** | 16-17 mm | 91 / 103 / 114 |

The arm cannot follow a 1 m/s target: it trails by up to 17 cm. The error is
**steady-state velocity lag, ~0.18 s x v** (linear in commanded speed), not a
start-of-leg transient — so an acceleration ramp does not fix it.

The failure mode this creates: the *commanded* target crosses `contact_gate` and
drops to `eef_speed`, but the *actual* tool is still ~15 cm behind carrying the
speed it built up, so it catches up and strikes the rope at roughly 4x the
intended contact speed. The gate is evaluated on the commanded position, which is
exactly the position that is not where the tool is.

Consequences for any fix:
- Gating on the commanded target is wrong whenever the arm lags.
- The arm's usable Cartesian speed is set by its PD gains, and at the shipped
  gains it is ~0.25-0.35 m/s. Commanding faster does not move the tool faster, it
  just builds lag.
- So the frame-count win cannot come from commanding a faster target. It has to
  come from **not simulating the no-contact legs at all** (teleport the arm, which
  is provably safe where the tool is clear of both rope and table), or from
  raising the arm's gains (changes the arm's contact behaviour too).

`sub8`, `admm2` and `cheapest` survived 5x4 pushes at `travel_speed=1.0`, but
they take different trajectories and so never hit the same state — that is luck,
not evidence of safety.

### Travel-speed safety curve (5 seeds x 4 pushes each)

| travel_speed | frames/push (median, 200 sampled pushes) | vs 0.25 | predicted lag | diverged |
|---|---|---|---|---|
| 0.25 (shipped) | 224 | 1.00x | 45 mm | — |
| 0.40 | 164 | 1.37x | 72 mm | 0/5 seeds |
| 0.50 | 142 | 1.58x | 90 mm | 0/5 seeds |
| 0.75 | 114 | 1.96x | 135 mm | (pending) |
| 1.00 | 98 | 2.29x | 180 mm | **non-finite** |

The win saturates exactly where the risk starts: 0.25 -> 0.40 buys 60 frames,
0.50 -> 1.00 buys only 44 more. 0/5 seeds over 20 pushes is weak evidence of
safety, not proof — the failure at 1.00 hit 1 of 5 seeds, so the rate there is
only known to be >= 1/20.

### Scoring method, corrected twice

1. **The reference must be `shipped`, not `gold`.** The question is not "which
   config is closest to the continuum limit" but "which cheap config behaves like
   the env that was already built and validated". `gold` (substeps 32, admm 8)
   answers a different question: how converged `shipped` itself is.
2. **Report divergence per push index, not just the final.** Rope pushing is
   chaotic, so a 4-push rollout amplifies any perturbation; a config that differs
   only at push 4 differs only through chaos, which is not a fidelity failure.
   Push 1 is the fidelity signal.

Measured against gold, `ts0.40` and `ts0.50` sit at ~0.02 m from push 1 and stay
flat — a consistent per-push offset, not amplification. But gold differs from
them in travel speed AND substeps AND admm, so that number decomposes nothing.

### The control this study needed

XPBD and ADMM accumulate with atomics, so two runs of the *same* config need not
be bit-identical. `shipped2` (identical settings to `shipped`) measures that
run-to-run noise. It is the resolution limit of every comparison above: a config
that differs from `shipped` by less than the `shipped`-vs-`shipped2` distance is
not distinguishable from noise at all.

### Confound checked and dismissed

Each config computes its own start via a 60-frame settle, and samples its action
sequence *from that start* — and `sample_push_action` rejection-samples, so a
tiny start difference could in principle flip a rejection and produce a totally
different push. Measured against gold: start states differ by at most **26 um**
of Chamfer, and the resulting actions by at most **8.5 um**. No flips. The
protocol's "identical actions" premise holds, so the ~2 cm divergences are
physics, not bookkeeping.

### The calibration that reframes the whole study

Scored against `shipped` (5 seeds x 4 pushes, identical starts and actions),
median Chamfer at push 1:

| config | push-1 divergence from shipped |
|---|---|
| `gold` (substeps 32, admm 8 — **2.4x more solver work**) | **0.0091 m** |
| `ts0.40` | 0.0142 m |
| `ts0.50` | 0.0220 m |
| `ts0.75` | 0.0358 m |

**The shipped env is itself ~1 cm from a far more converged reference.** So ~1 cm
of Chamfer is the inherent resolution of this simulation, not evidence against a
cheap config — and `SUCCESS_CHAMFER_M` (2 cm) is only about twice it. A config
whose divergence is at or under gold's is not meaningfully worse-resolved than
the env we already have.

By that bar `ts0.40` is in (1.4 cm, vs gold's 0.9 cm at 2.4x the cost),
`ts0.50` is borderline, `ts0.75` is out.

Still needed to make this rigorous: `shipped2`, an identical rerun. XPBD/ADMM
accumulate with atomics, so if a config's own rerun differs by ~1 cm then none of
these numbers resolve anything and the solver budget can be cut freely.

### The sim is non-deterministic, and that changes what the safety evidence means

`travel_speed = 1.0` was run three times at 5 seeds x 4 pushes:
**diverged, diverged, clean.** Same config, same seeds, same actions.

XPBD and ADMM accumulate contact forces with atomics, so the reduction order
varies run to run and a marginally-stable configuration fails stochastically.
Consequences:

- The divergence at 1.0 m/s is real but probabilistic (~2/3 of 20-push runs).
- "0/5 seeds diverged" at 0.40 and 0.50 is therefore much weaker evidence than
  it appears — one clean 20-push run does not bound a stochastic failure rate.
  Claiming a travel speed is safe needs hundreds of pushes, or a fix that removes
  the mechanism (re-syncing the tool to its target before the gate is crossed)
  rather than a speed tuned to sit just below it.
- It also puts a floor under every fidelity number here: two runs of the *same*
  config differ by some nonzero amount, and no comparison can resolve below it.

### Divergence is seed-dependent: contact bifurcations, not uniform error

Per-seed push-1 Chamfer to `shipped`:

| seed | gold | ts0.40 | cheap |
|---|---|---|---|
| 0 | 0.0169 | 0.0142 | 0.0129 |
| 1 | 0.0047 | 0.0024 | 0.0195 |
| 2 | **0.0003** | **0.0002** | **0.0011** |
| 3 | 0.0091 | 0.0155 | 0.0162 |
| 4 | **0.0676** | 0.0380 | **0.1015** |

Seed 2 is essentially identical under every config; seed 4 is the worst under
every config **including gold**. Those pushes are contact bifurcations — a
glancing contact that either catches the rope or does not — and any perturbation
whatsoever flips them. So:

- the **median** across seeds is the fidelity statistic, and the max is dominated
  by bifurcating pushes that say nothing about a config's quality;
- a `worst` of 10 cm is not an instability, it is one push that was always going
  to be decided by a coin flip.

This is the same lesson session 3 recorded ("tune on medians across seeds or not
at all"), now with the mechanism identified.

### Final fidelity table (5 seeds x 4 pushes, identical starts and actions)

Median Chamfer to `shipped` after push 1 — the fidelity signal:

| config | speedup (contended) | push-1 divergence |
|---|---|---|
| `shipped2` (identical rerun — **the noise floor**) | 0.96x | **0.0006** |
| `gold` (substeps 32, admm 8) | 0.32x | 0.0091 |
| `s_sub8` (substeps 8) | 1.97x | 0.0104 |
| `ts0.40` (travel 0.40) | 1.34x | 0.0142 |
| `s_admm2` (admm 2) | 2.28x | 0.0159 |
| `s_cheap` (substeps 8, admm 2, xpbd 8) | 5.52x | 0.0161 |
| `s_cheapest` (substeps 8, admm 1, xpbd 8) | **8.38x** | 0.0180 |

Run-to-run noise is 0.6 mm, so the sim is near-deterministic and these
differences are real, not measurement error. The shape is the point:
**gold sits at 9 mm and every cheaper config lands in a 10-18 mm plateau.**
Leaving the shipped trajectory at all costs ~1.5 cm; going much further costs
almost nothing more — `s_cheapest` at 8.4x is no worse than `s_admm1` at 3.8x.
That is what contact bifurcations look like.

`cheap` (0.0162) vs `s_cheap` (0.0161) also confirms the earlier `cheap` run
inherited `travel_speed = 0.25`, so it is a clean solver-only comparison.

### Systematic bias: checked, inconclusive

Median per-push rope displacement, to see whether a cheap config under-pushes:

| shipped | shipped2 | gold | s_sub8 | s_admm2 | s_admm1 | s_cheap | s_cheapest |
|---|---|---|---|---|---|---|---|
| 0.0107 | 0.0107 | 0.0146 | 0.0089 | 0.0135 | 0.0139 | 0.0099 | 0.0126 |

No monotone trend with solver budget (gold moves the rope 36% *more* per push
than shipped; `s_sub8` 17% less), so there is no evidence of a systematic
under-push — but 20 pushes is far too few to resolve 20-30% differences in a
quantity this heavy-tailed. `shipped2` at 1.004x confirms the metric itself is
sound. **Re-check on many more seeds before collecting a dataset at a cheaper
budget**; this study sizes the speed/fidelity trade, it does not certify the
dynamics distribution.

### Is the distance gate a no-op at default settings? Almost.

`prechange` (the env with `push()` as it was, via `git stash`) vs `shipped` (the
rewritten walk at `travel_speed = eef_speed`): **0.0014 m** at push 1, against a
0.0006 m run-to-run noise floor.

So it is not bit-identical. The old walk split each leg into `ceil(L/step)` EVEN
sub-steps; the new one takes full `eef_speed` steps and clips the last. Same
frame count, sub-millimetre differences in the intermediate targets, and ~1.4 mm
of rope by the end of a push. For scale: run-to-run noise 0.6 mm, this rewrite
1.4 mm, doubling the solver budget 9.1 mm, success threshold 20 mm. Negligible in
practice, but it is a change, not nothing.

### `settle_frames` is almost pure cost

Chamfer from the rope at settle-frame k to settle-frame 40, with
`settle_frames=0` so the measurement starts the instant the tool lifts away
(3 seeds x 3 pushes):

| frame | 0 | 4 | 8 | 12 | 16 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| worst push | 0.0014 | 0.0012 | 0.0011 | 0.0009 | 0.0008 | 0.0006 | 0.0003 |
| quietest push | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.00003 |

The rope is already within 1.4 mm of its final pose **before the first settle
frame runs**, and what remains decays smoothly — this is the documented creep,
not ringing. The 20 settle frames are ~9% of a push and buy ~1 mm.

The reason is a coupling worth remembering: the *lift* leg is ~28 frames at
`eef_speed`, and the rope relaxes during it. Cutting `settle_frames` is therefore
only safe while the lift stays slow — speed the lift up via the travel gate and
the settle starts doing real work again.

## Rope leaves the workspace under random rollouts (pre-existing, not the speed change)

5 rollouts x 8 random pushes, counting degenerate fallback actions (the
full-x-range sweep `sample_push_action` emits when no start point clears the
rope) and ropes ending outside `WORKSPACE_X`:

| defaults | fallbacks / 40 pushes | ropes outside x / 5 rollouts |
|---|---|---|
| new (8/2/8) | 14 | 2 |
| old (16/5/16) | 8 | 3 |

**Not caused by the solver-budget change** — both configs hit it heavily, and the
two measures disagree in direction. The comparison is also inconclusive by
construction: pushes within a rollout are strongly correlated (once the rope is
out of position, every later push falls back), so the effective sample is ~5,
not 40.

The finding that matters is what both share: **20-35% of random pushes degenerate
and 40-60% of 8-push rollouts end with the rope partly out of reach.**
`ROPE_PLACEMENT_MARGIN` reserves approach room at the *start* and does not stop
the rope being pushed out later, which the constant's own docstring anticipates.

Consequences for the RL baseline (branch `hongyu/rope-rl-agent`):
- a 20-push episode will spend a large share of its steps in states with no valid
  action, so the action distribution is polluted and episodes stall;
- this is an episode-design question (horizon, a termination condition on the
  rope leaving the box, or workspace geometry), not a physics one;
- it needs a larger-sample measurement first — count per *rollout*, not per push,
  across tens of seeds.

## Batched worlds (branch `hongyu/rope-rl-agent`)

`ModelBuilder.replicate(template, world_count=N)`, ground plane added once to the
outer builder, `IKSolver(n_problems=N)`, MuJoCo budgets scaled `64N`/`16N`.
Worlds are replicated **without spatial offset** — they share coordinates, and
the tiled camera renders each separately, so one camera pose serves all.

### Scaling (RTX 5090, defaults, isolated GPU)

| worlds | contact pairs | ms/frame | s/push | s/push/world | speedup |
|---|---|---|---|---|---|
| 1 | 309 | 8.38 | 1.89 | 1.8900 | 1.0x |
| 2 | 618 | 8.59 | 2.14 | 1.0700 | 1.8x |
| 4 | 1236 | 8.78 | 2.49 | 0.6225 | 3.0x |
| 8 | 2472 | 8.94 | 2.94 | 0.3675 | 5.1x |
| 16 | 4944 | 9.09 | 3.04 | 0.1900 | 9.9x |
| 32 | 9888 | 9.88 | 3.38 | 0.1056 | 17.9x |
| 64 | 19776 | 12.24 | 4.31 | **0.0673** | **28.1x** |

64 worlds cost 1.46x one world's frame time while doing 64x the work, exactly as
the dispatch-bound measurement predicted. **Contact pairs are exactly linear**
(309 per world) — Newton generates pairs within worlds, so the quadratic
broad-phase risk that would have killed this never materialises and the
unfiltered `CollisionPipeline` the ADMM coupling needs is safe to keep.

Total against the session's starting point: 10.26 s -> 0.067 s per push, **~153x**.

`push_s` grows slowly with N because a batched push runs to the *longest* world's
frame count while finished worlds hold their pose. With ~224 frames typical and
~400 worst-case, that is ~40% waste at large N — the obvious next optimisation is
to give every world the same frame budget and scale its clear-of-rope speed to
fit, which is free because contact speed is only constrained near the rope.

### Worlds are independent — verified, not assumed

Overlapping worlds that secretly collided would look like plausible physics, so:

| check | result |
|---|---|
| 4 worlds, identical actions -> max spread between them | 0.00070 m |
| world 0's result shifted by neighbours doing different pushes | 0.00044 m |
| (control) how far the neighbours actually moved | 0.0559 m |

Both sit at or below the 0.6 mm run-to-run nondeterminism floor measured earlier,
so the residual is atomics ordering, not coupling.

## Does a fresh policy ever touch the rope? Yes — ~46% of the time

Worry: `sample_push_action`'s docstring says "a uniformly random sweep across the
table almost never touches the rope", which would make a raw 4-D action space
nearly signal-free for RL and force a reparameterisation (aim at a segment,
choose an approach angle) before PPO could learn anything.

Measured instead (4000 sampled actions against a straight centred rope, counting
a sweep as contact when the start->end segment passes within tool+rope radius):

| action source | touches rope | median sweep |
|---|---|---|
| uniform in the action box | **45.7%** | 0.271 m |
| fresh PPO policy (mean 0, log_std -0.5) | **46.4%** | 0.253 m |

So the premise was wrong at this env's scale, twice over: contact is common, and
a mean-zero Gaussian policy does *not* collapse to degenerate near-centre sweeps.
The workspace is 0.40 x 0.68 m with a 0.26 m rope in the middle, so a random
chord crosses it about half the time. The upstream docstring's claim looks
inherited from a larger table and was never re-checked at this scale — it does
not invalidate `sample_push_action`, whose value is guaranteeing contact *and* a
useful overshoot rather than merely making it likely.

Consequence: the reward signal is available from step one, so a flat early
learning curve is a sample-budget statement, not an exploration failure. No
action-space reparameterisation is needed, and building one would have been
fixing an imaginary problem.

## RL baseline: the floor, and two invalid comparisons I made

### Random-action floor (320 episodes, horizon 10, 32 worlds)

| | |
|---|---|
| success rate | 0.003 |
| start Chamfer (median) | 0.1464 m |
| final Chamfer (median) | 0.1922 m |
| **distance closed (median)** | **-0.0339 m** |
| diverged episodes | **0** |

Random pushes do not merely fail to help — they end **3.4 cm farther from the
goal** than they started. So the floor is negative, and "not making things worse"
is already better than acting randomly.

The task as posed is demanding: episodes start ~15 cm from the goal and success
needs < 2 cm, i.e. closing ~87% of the distance. If the point is an informative
baseline curve rather than a solved task, a gentler goal distribution (smaller
rigid transforms) would say more at this sample budget.

**0 divergences in 3200 pushes** confirms the start-clearance projection fixed
the root cause — the unprojected run went non-finite within 2240 steps.

### Two comparisons that were not comparisons

1. **Final Chamfer across runs.** The training log recorded final Chamfer and the
   control reported distance closed; the runs draw different goals from different
   seeds, so absolute Chamfer is incomparable between them. I nearly read
   "0.144 vs 0.192" as the policy winning. Fixed: episodes carry their starting
   Chamfer and both report `closed = start - final`.
2. **Mean against median.** The training log reports a mean over envs; the
   evaluator reported a median. Chamfer changes are heavy-tailed, so the mean
   sits systematically below the median and the gap is an artefact of the
   statistic. Fixed: the evaluator reports both.

Both are the same underlying error — comparing two numbers that were never
measuring the same thing — and both looked like real signal.

### Reset really does heal a NaN'd sim

The divergence-recovery path assumed it. Now tested (`test_rope_vector.py`): NaN
the whole `body_q`, reset, and require both a finite read-back and a sane
subsequent step. Without this, one non-finite push would have poisoned every
later episode with NaN observations and the run would have degraded silently
rather than failed.

## CPU overhead now dominates the batched push

At 64 worlds a training iteration (20 pushes) costs ~121 s where the measured
batched-push cost predicts ~86 s. The ~35 s gap is **CPU-side, not GPU**:
`RopeScene._push_targets` walks each world's waypoints in a Python loop and
recomputes the distance gate per world per frame — roughly 12,800 small numpy
calls per batched push at N=64.

This matters more as the batch grows: GPU cost is flat in `world_count`, so this
Python work is now the part that scales with it. Vectorising the walk across
worlds (advance all worlds one frame at a time, one `(N, segments, 2)` distance
call instead of N small ones) should recover most of it.

Not done yet, deliberately: the walk is sequential *within* a world (each step's
length depends on the gap at the current position), so vectorising it is a
state-machine rewrite, and it should land with an exact-equivalence check against
the current implementation rather than while two training runs are in flight.
