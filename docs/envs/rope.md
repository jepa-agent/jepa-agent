# Rope manipulation (Newton, Franka FR3)

Deformable rope manipulation behind `jepa_agent.envs.rope.RopeAgentEnv`, built on
NVIDIA's [Newton](https://github.com/newton-physics/newton) physics engine. A
port of DINO-WM's PyFlex [`env/deformable_env`](https://github.com/gaoyuezhou/dino_wm/tree/main/env/deformable_env)
rope task: same 4-D planar push primitive, same one-frame-per-primitive episode
structure, same Chamfer metric, same goal construction.

The roadmap had descoped this env because the FleX original "requires an
unmaintained custom NVIDIA FleX build". Newton removes that blocker: it is
pip-installable (`envs-rope` extra), needs no custom native build, and ships a
first-class rod model plus the Franka asset.

The sim is built lazily on first use, so the wrapper can be constructed — and its
pure `evaluate` called, e.g. from a reward callback in a dataloader worker — on
nodes with neither Newton nor a GPU. Stepping and rendering need CUDA.

| | |
|---|---|
| registry name | `rope` |
| requires | `jepa-agent[envs-rope]` and a CUDA device (Warp JIT-compiles kernels on first run; the Franka URDF is downloaded and cached once) |
| state | `(rope_segments × 7,)` float32 — every rod segment's pose `(px, py, pz, qx, qy, qz, qw)`, flattened. Default 20 segments → 140 dims. This is exactly Newton's `body_q` rows for the rod, so restore is an assignment, not a reconstruction |
| action | `(4,)` `[x_start, y_start, x_end, y_end]` in metres: where the tool tip enters the table plane and where it leaves it. **One action is a whole approach–sweep–retract primitive**, not a per-timestep joint command — as upstream, where `flex_env.step` expands the same 4 numbers into tool waypoints |
| observation | `visual` uint8 HWC at `image_size` (default 224²) raytraced headlessly by Warp; `proprio` = `zeros(1)` placeholder (upstream's rope env passes a dummy proprio too — the arm returns to the same home pose between primitives, so nothing about it carries information) |
| knobs (constructor kwargs) | `image_size`, `device`, `settle_frames_on_reset`, plus any field of `RopeSceneConfig` (rope length/segments/radius/density, `bend_stiffness`, `stretch_stiffness`, tool geometry, camera placement, solver iteration counts, `use_cuda_graph`) |
| per-episode `reset` params | none |
| vectorization | no gymnasium surface → `SyncVectorAgentEnv` only |

## Scene

- **Rope** — a Cosserat rod (`newton.Rod` + `ModelBuilder.add_rod`): capsule
  bodies joined by rod joints with separate stretch, shear, bend and twist
  stiffness, solved by `SolverVBD`. PyFlex's rope was a particle cloud with
  cluster constraints whose single `stiffness: 0.8` knob was remapped onto
  `cluster_spacing` and a global stiffness; here `bend_stiffness` and
  `stretch_stiffness` are named parameters with physical units.
- **Arm** — the stock Franka FR3 (`fr3_franka_hand.urdf`, fetched by
  `newton.utils.download_asset`), fixed base, solved by `SolverMuJoCo` from PD
  position targets with full gravity compensation. Upstream used an xArm6.
- **Tool** — a slender capsule welded to the hand body, reaching past the closed
  fingers. Upstream's rope config is `gripper: False, pusher_len: 1.0`: the rope
  task pokes and sweeps with a stick and never grasps, so the Franka gets a stick
  too and its fingers are commanded shut.
- **Coupling** — `SolverCoupledProxy` exposes the hand and finger bodies to VBD as
  virtual proxies, so the rope feels the MuJoCo-solved arm.
- **Control** — `newton.ik.IKSolver` (position + rotation + joint-limit
  objectives) tracks tool-tip waypoints, replacing upstream's PyBullet
  `calculateInverseKinematics`. The IK model is a Franka-only copy, so the solver
  never sees the rope's bodies.

Arrangement and tuned constants follow Newton's shipped
`examples/multiphysics/example_franka_cable_ik_pick_place.py` (Apache-2.0), whose
cable settings mirror IsaacLab's `franka_cable_env_cfg`.

## Units

**SI metres, z-up.** DINO-WM's numbers are FleX world units, not metres, and do
not carry over: its rope is 2.5 long and its action box is 8×8, about 3× the rope
length per side, which no real arm can reach. Ported constants were rescaled by
the rope length:

| | DINO-WM (FleX units) | here (metres) |
|---|---|---|
| rope length | 2.5 | 0.26 |
| action box | ±4 (8 × 8) | x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34] |
| start clearance from rope | 0.2 | 0.035 |
| sweep overshoot past the rope | 1.0 | 0.13 |
| frame size | 224² | 224² |
| primitives per episode | 20 | 20 (a dataset convention, not an env constant — the episode layer sets the horizon) |

The box was measured, not guessed: sweeping the tool tip across the table and
reading back its tracking error puts the FR3's usable planar region at x ≥ 0.32
(nearer the base the arm folds on itself) and radius ≤ ~0.80 m — the far corner
(0.72, 0.34) is 0.796 and tracks to 3 mm, while (0.78, 0.30) is 0.836 and misses
by 26 mm.

Both spans must exceed `rope_length` *plus* `ROPE_PLACEMENT_MARGIN` at each end
(pinned by a test). Bare fitting is not enough: actions are aimed through the
rope from a start point beside it, so the tool needs somewhere to stand on every
side. A rope hard against the boundary can only be approached from one side, and
every push then drives it further out until no valid action exists — random
rollouts ratchet it into a corner and stall. Sampled starts and goals keep the
margin; a rope can still be *pushed* to the boundary later, which is a real state
this env can reach.

## Action semantics

One `step` action becomes four tool-tip waypoints, tracked by IK at
`eef_speed` (default 0.25 m/s), then a settle:

```
(x_start, y_start, hover_height)   travel in above the start
(x_start, y_start, push_height)    descend
(x_end,   y_end,   push_height)    sweep  <- this is the push
(x_end,   y_end,   hover_height)   retract
                                   + settle_frames with the arm parked
```

The wrist yaws to `atan2(Δy, Δx)`, as upstream does — a round stick does not care
geometrically, but yawing keeps the arm trailing the sweep instead of folding the
elbow into the table. `push_height` (5 mm) is below the rope's radius, so the
tool's shaft does the pushing rather than its cap. Endpoints outside the
workspace are clamped, not rejected: an unreachable target would otherwise leave
IK saturated against the joint limits with the tool somewhere other than
commanded.

The arm is re-homed at every reset, which is upstream's convention
(`flex_env.step` calls `reset_robot(rest_joints)` before each primitive). The
episode state is therefore the rope alone.

## Random action sampling

`sample_push_action` (pure, in `envs/rope/state.py`) ports upstream's
`sample_deform_actions`. It is deliberately **not** uniform over the action box:
a uniformly random sweep across a 0.39 × 0.52 m table almost never touches a
0.32 m rope, and the resulting dataset would be mostly no-ops. Instead it draws a
start uniformly, rejects any within `START_CLEARANCE` of the rope, picks a rope
segment at random, and ends the sweep `PUSH_OVERSHOOT` past that segment along
the same ray — so the tool travels *through* the rope. Measured: 500/500 sampled
sweeps pass within 2 cm of the rope.

## Success criterion

Symmetric Chamfer distance between the goal and current rope point clouds
(segment centres), with the same definition as upstream's `chamfer_distance`
(`dis_xy + dis_yx`, mean nearest-neighbour in both directions):

```
success  <=>  chamfer_distance(goal_positions, state_positions) < 0.02 m
```

`metrics["chamfer_distance"]` reports the distance itself.

**This threshold is a deviation, and a deliberate one.** DINO-WM ships
`success_threshold = 0` for the deformable envs, i.e. success is never declared
and only the distance is ever reported. A criterion that can never fire is
useless to a planner, so this port picks a real one: 2 cm is about three rope
radii and 5% of the rope length, the scale at which two rope configurations read
as the same shape in the 224² frame. Like every success constant in this repo it
is a science constant (`SUCCESS_CHAMFER_M`, pinned by `TestSuccessCriterion`);
planning success rates are only comparable across runs that share it.

## Goals, and where they are

A goal is **not drawn into the observation**. It is a rope state, and it reaches
the two consumers by two different routes:

- **The env** gets the privileged `state_g` and scores it: `evaluate(state, task)`
  is Chamfer distance to that state. Nothing is rendered.
- **The agent** is shown a *goal image*: `planning.tasks.from_random_state` calls
  `env.reset(seed, state_g)` and keeps the frame the env emits as an `ObsGoal`.
  So the goal is a second image of the same scene, with the rope in the target
  configuration and the arm at home — exactly the DINO-WM convention.

That round trip is only sound because restoring a goal is exact. A goal state
comes out of `transform_state` and has never been through the simulator, so it
exercises the restore path harder than a recorded state does; a test covers it.

`scripts/render_rope_rollout.py` renders that goal frame as the video's third
panel, which is the quickest way to see what a given episode is aiming at.

`sample_random_goal_state` rigidly moves the start rope — yaw `U(0, 90°)` about
its own centroid plus an in-plane offset — and never re-simulates it, so a goal
is always a physically achievable rope shape. This is upstream's
`transfer_state(state, scale=1, theta~U(0,90°), delta~U(-1,1))`, lifted from
point clouds to poses so the result is a *restorable* state. A goal that lands
partly off the table is slid back inside the workspace rather than resampled, so
goal sampling always terminates.

Note what this makes the task: since starts are straight ropes and goals are
rigid motions of them, a `random_state` goal is always a *straight rope,
relocated* — the task is to translate and rotate the rope, never to bend it into
a named shape. That is upstream's rope task as written. Goals that are genuinely
bent come from the task sources that replay recorded trajectories (`dset`,
`segments`), where `state_g` is a rope configuration some earlier push produced.

## Reproducibility

Two different things, and only one of them holds.

**State restore is exact.** `reset(seed, state)` reproduces the state vector
bitwise, including after an arbitrary number of pushes, and including for a
synthetic state no simulator produced (pinned by tests). Two things are needed,
and each was a bug first:

- VBD is position-based and caches `body_q_prev`, contact multipliers and a
  coupling snapshot from the previous step, so a restore that only moved the
  bodies read as motion over one `dt` — 1.2 m of rope launch on the very next
  frame, diverging to 13 m within ten. The scene calls `solver.reset(state)`,
  Newton's documented hook for resetting environments, and follows it with
  `CollisionPipeline.reset_contact_matching()` to drop contact correspondence
  across the discontinuity.
- That reset must be passed **`flags=0`**. Its default resets every state
  quantity, and a `BODY_Q` reset means *copy `model.body_q`* — the build pose —
  not "keep what was just authored". With the default it silently discarded the
  restored poses, so every episode began at the straight build rope and
  `sample_random_start_state` had no effect at all. It also made the obvious
  restore test pass vacuously, since "the start" was the build pose too; the
  test suite now asserts that sampled starts differ from the build pose and
  from each other.

**Rollouts are not bitwise reproducible.** Replaying identical actions from a
bitwise-identical restore gives rope states differing by ~2–3 mm after one push
and ~0.1–0.4 m after three. The per-step difference is GPU contact
nondeterminism (atomics make reduction order vary, and float addition is not
associative); the growth is chaos — contact-rich deformable dynamics amplify it.
This is a property of the simulator, not of the wrapper, and it rules out the
bitwise expert-replay test that pins the ManiSkill port. Compare rollouts
statistically, not exactly.

## Settling and creep

Two different settles, with different jobs:

- `start_settle_frames` (60, used by `sample_random_start_state`) is not
  optional. A start is placed by rigidly transforming the model's build pose,
  which is not an equilibrium: simulating it moves the rope ~1.4 cm (0.8 cm of
  Chamfer) over the first few frames. Without settling, every episode would open
  with a visible lurch no action caused.
- `settle_frames_on_reset` (0) governs *restoring* a state, and is zero so that
  a restore stays bit-exact. Raise it only when restoring a state that has not
  been through the simulator and whose exactness you do not need.

The rope does not come fully to rest. After the initial settle converges (~10
frames) it creeps slowly and indefinitely — of the order of 0.1–10 mm of Chamfer
over 20 parked frames, seed-dependent, and growing over hundreds. It is below the
2 cm success threshold but not negligible against it, and it is a small amount of
dynamics a world model cannot attribute to any action. The restore itself adds
nothing on top: settling from a restored state matches settling from the same
state with no intervening push, which is what the restore test asserts (as a
*difference* between two settles, not an absolute bound, so it tests the restore
rather than the creep).

Drift is measured in Chamfer over positions, never as a max-difference on the raw
state vector: rod segments are round capsules that twist freely about their own
axis, so a quaternion difference can be near its maximum while the rope has not
moved at all. That distinction is easy to get wrong and looks like an explosion.

## Performance

One push primitive is ~200 frames × 10 substeps. On an RTX 5090:

| | wall time per push |
|---|---|
| eager launches | ~36 s |
| CUDA graph capture (default) | ~3 s |

Graph capture is on by default (`use_cuda_graph`) and produced identical results
in testing; it falls back to eager launches on CPU or if capture fails.
`substeps` must stay even under capture, since the state double-buffer swaps once
per substep. First run in a process additionally pays Warp kernel compilation
(~1–2 min, then cached in `~/.cache/warp`) and, once ever, the Franka asset
download.

## Rendering

Frames come from `newton.sensors.SensorTiledCamera`, a **Warp raytracer** — no
OpenGL, EGL or X11 context — so observations and videos work over SSH and on
cluster nodes. Two cameras are configured: the observation camera and a wider
scene camera used only by the rollout video script.

The observation camera is a 41° three-quarter view from the far side of the
table, looking back past the rope towards the arm (upstream's angled
`camera_view: 1`, not its top view). Three constraints fix it, and they rule out
the obvious choices:

- it must not sit on the rope's axis — a rope seen end-on is one line;
- it must not sit at shoulder height on the arm's side, where the upper links
  sweep through frame;
- it must not look straight down, the tempting choice for a planar task: the hand
  is then directly between the camera and the rope for the whole sweep, exactly
  when the observation matters most, and pulling the camera back does not fix it.
  Viewed obliquely from the far side the hand projects *above* the rope instead
  of onto it.

## Rendering a rollout

```bash
uv run --extra envs-rope python scripts/render_rope_rollout.py --seed 3 --pushes 8
```

Writes a side-by-side `outputs/rope/rope_random_actions.mp4` (wide scene view next
to the exact frame the env returns) and `..._obs.mp4` (the observation stream
alone).

## Provenance

- Task, action primitive, goal construction, Chamfer metric and action sampler:
  DINO-WM `env/deformable_env` (MIT, Gaoyue Zhou et al.).
- Solver stack, coupling, IK setup and physical constants: Newton's
  `example_franka_cable_ik_pick_place` (Apache-2.0, The Newton Developers),
  mirroring IsaacLab's `franka_cable_env_cfg`.
