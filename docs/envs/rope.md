# Rope manipulation (Isaac Lab 3.0, Newton)

A Franka FR3 pushes a planar rope on a table. Isaac Lab owns the kit-less
simulation context, Newton MuJoCo-Warp solver, collision pipeline, CUDA graphs,
and lightweight Newton Warp renderer. The scene uses Isaac Lab's native
`NewtonBuilderCfg` resource to emit the calibrated arm, welded stick tool, and
rope geometry. No Isaac Sim or OVRTX runtime is required.

The package is `jepa_agent.envs.isaaclab`; reusable scene, arm, and configuration
code lives there, with rope-specific geometry, state utilities and wrappers in
`rope/`. Simulator imports are lazy: construction, goal/action sampling from
stored states, and evaluation need only NumPy.

## Install and interface

Simulation requires Python 3.12: Isaac Lab 3.0 does not support Python 3.13 or
newer. The base package and pure rope state/evaluation utilities still support
Python >=3.12 without the simulator. The dependency's Python 3.12 marker keeps
the base package universally lockable; requesting `envs-isaaclab` on newer Python
skips Isaac Lab rather than installing a compatible runtime. Both rope wrappers
check this requirement before importing simulation code. Install with:

```bash
uv sync --python 3.12 --extra envs-isaaclab
uv run --no-sync python scripts/render_rope_rollout.py --seed 3 --pushes 8
```

The first simulation downloads the Franka URDF and compiles Warp kernels. CUDA
is required for this environment's supported runtime. `envs-metaworld` and
`envs-isaaclab` cannot coexist because their upstream MuJoCo pins conflict.

| Interface | Contract |
|---|---|
| Registry/config | `isaaclab_rope` / `env=isaaclab_rope` |
| Scalar wrapper | `jepa_agent.envs.isaaclab.rope.wrapper.RopeAgentEnv` |
| Native batch | `jepa_agent.envs.isaaclab.rope.vector.RopeVectorAgentEnv(num_envs=N)` |
| State | float32 `(rope_segments * 7,)`, segment poses `(px, py, pz, qx, qy, qz, qw)`; 84 values by default |
| Action | metric XY endpoints `[x_start, y_start, x_end, y_end]` |
| Observation | `visual`: uint8 HWC RGB, 224×224 by default; `proprio`: `zeros(1)` |
| Knobs | `image_size`, `device`, `settle_frames_on_reset`, `start_settle_frames`, and `RopeSceneConfig` fields |
| Episode parameters | None |

The previous `envs-rope` extra, `envs.newton` imports and `newton_rope` registry/config
name are replaced. The `rope_model` option and XPBD/VBD variants are removed.
Replay compatibility applies to the retained planar-chain state convention;
old cable datasets are unsupported.

## Observation camera

Collection, planning and evaluation use the same fixed scene view from
`RopeSceneConfig`: eye `(0.95, -0.50, 0.85)` m, target `(0.52, -0.04, -0.25)` m,
vertical FOV 56°. This locally validated framing keeps the complete table and
its legs in view, with the push tool and robot shadows. Collection stores
224×224 RGB from this pose; the 448×448 preview uses the identical framing.

These defaults replace the earlier workspace camera and infinite tabletop.
Earlier images and checkpoints belong to a different RGB domain. Restoring only
the three camera settings does not restore that domain: table geometry and
lighting have also changed. Regenerate training data and retrain, or use the
complete historical environment revision recorded with the checkpoint. External
collections and checkpoints must be checked against their recorded provenance.

## One planar rope model

The rope is the former default `mujoco_chain`: 12 capsule links over 0.26 m,
with a root constrained to x/y/yaw and 11 vertical hinges (14 DOF total).
It shares the arm's MuJoCo-Warp solver; no second solver or ADMM coupling runs.
It cannot lift or twist out of the table plane. `chain_bend_stiffness=0.003`
provides resistance toward straight, with damping 0.001 and a 0.7 rad hinge limit.
Planar-root friction substitutes for table friction because the constrained
height removes normal loading. Hinge springs give the rope shape memory, so it
can relax after a push; this is a modeling limitation.

Units are metres and the frame is z-up. Push endpoints are clipped to
x ∈ [0.32, 0.72], y ∈ [−0.34, 0.34], the FR3's calibrated reachable workspace.
Sampled starts/goals reserve a 0.05 m placement margin for approach room.

## Push, goals, and reset

Each action executes approach above the start, descend, sweep to the endpoint,
retract, return home, and settle for 60 frames. The wrist yaws along the push.
The default tool speed is 0.25 m/s. `travel_speed` equals `eef_speed` by default:
a faster target can outrun the arm's controller and cause a hard impact.
The contact gate must clear one full fast step plus the two contact radii.

The arm returns home before observations so the previous push direction is
not encoded by a leftover arm pose. Sampled starts settle for 60 frames.
Restoring a stored state uses zero settle frames by default to preserve the
authored poses; set `settle_frames_on_reset` for states that need settling.
Reset clears velocities and invalidates Isaac Lab's solver history.

The action sampler aims through the rope from a clear starting point with a
0.13 m overshoot. Goals rigidly rotate/translate the start rope and stay inside
the placement workspace. Goals are separate state/image targets and never drawn
into the observation. Success remains:

```text
chamfer_distance(goal_positions, state_positions) < 0.02 m
```

Chamfer is the sum of the mean nearest-neighbour distances in both directions.
`SUCCESS_CHAMFER_M` is fixed in the state utility and tested on CPU.

## Throughput and batching

`RopeVectorAgentEnv` simulates N collision-isolated Newton worlds in one Isaac
Lab context. Worlds use the same local coordinates, without spatial offsets;
the tiled renderer separates them. `step` accepts `(N, T, 4)` and returns
observations/states with leading `(N, T)` axes. `render_obs=False` avoids camera
construction entirely and returns `(N, 0, 0, 3)` visual arrays on reset.
The diagnostic `scene` camera is created only when requested.

Isaac Lab permits one live simulation context per process. Use a native batch
for concurrent worlds, or separate processes for independent scenes. Call
`close()` before constructing another live scene; pure wrappers can coexist.
The packaged planning configuration selects `RopeVectorAgentEnv` automatically.
The per-sample adaptation protocol (`agent.per_sample=true`) requires independent
scalar scenes and is rejected; use `agent.per_sample=false` for this native batch.

Physics and camera CUDA graphs are managed by Isaac Lab. Measure throughput
after compilation/warmup, recording batch size, device and whether rendering
is enabled. A batch waits for its longest push primitive, but each world's full
body,
joint, IK and control state is captured on device at the end of its own push
plus settle interval. States are restored and solver history is cleared at the
batch boundary, so extra waiting time does not alter the returned transition
or the next push. Intermediate `on_frame` callbacks show the live simulation;
only the batch-boundary observations use the captured completion states.
Historical timings
from the standalone Newton implementation do not establish migration speed.
GPU contact results need not be bitwise repeatable; compare trajectories with
measured tolerances. Non-finite results raise rather than entering a dataset.

### Migration throughput smoke

On one RTX 5090, Python 3.12 / Isaac Lab 3.0.0, default physics and 224×224
observations, one warmup push followed by three timed repeats of the same push
from each world's restored start gave these median rates. Timing includes the
whole primitive and its observation, excluding reset and compilation. Seeds are
`range(num_envs)`; larger batches can wait for a longer path.

| Worlds | Images enabled (env-pushes/s) | Images disabled (env-pushes/s) |
|---|---|---|
| 1 | 0.75 | 0.80 |
| 4 | 2.62 | 2.65 |
| 16 | 7.49 | 7.59 |

Warmed observation renders took roughly 0.4 / 1.0 / 3.2 ms per batch at
1 / 4 / 16 worlds. Three repeats are a smoke, not a statistical benchmark;
the small rendering-on/off reversals at four worlds reflect timing variation.
These numbers compare batch sizes within the new runtime, not against the
standalone Newton implementation.

## Provenance

The task, goal construction, Chamfer metric and action sampler follow DINO-WM
`env/deformable_env` (MIT). FR3 gains, tool geometry, IK and contact parameters
follow Newton's Franka cable examples (Apache-2.0, The Newton Developers).
Runtime integration uses Isaac Lab 3.0's native Newton backend and renderer.

## Dataset

`scripts/collect_isaaclab_rope.py` drives the registered environment and writes
LeRobot v3.0 `train/` and `val/` splits through `CollectionWriter`. The default
32-episode batch uses a seeded 90/10 split: 29 train and 3 validation episodes.
Episode seeds, runtime versions, source hashes and scene settings travel in
the split metadata. The loader uses the default 12-segment `ROPE_SPEC` (84/4/1
state/action/proprio widths); native-cable preview files are incompatible.

```bash
uv sync --python 3.12 --extra envs-isaaclab --extra train
uv run python scripts/collect_isaaclab_rope.py \
  --out "$DATASET_DIR/isaaclab_rope" --episodes 32 --pushes 20 --seed 42
bin/ja data verify "$DATASET_DIR/isaaclab_rope"
```

The installed-wheel entry point is
`python -m jepa_agent.data.envs.isaaclab_rope_collect`. Collection stores exact
224×224 RGB observations, pose states and state-conditioned outgoing pushes.
Twenty pushes produce 21 rows, with a terminal zero action that is not executed.
Rewards are zero; playback timestamps index pushes at 1 FPS, not simulated time.

Use a fresh destination and staging siblings (`.<name>.raw`,
`.<name>.converting`, `.<name>.collecting`). Interrupted artifacts are preserved;
choose a fresh output or inspect them before retrying. The claim error explains
safe removal after confirming no collector is active. Conversion publishes a
complete dataset before checksums are written; if interrupted in that gap, run
`bin/ja data checksum "$DATASET_DIR/isaaclab_rope"` and verify it again.

Train with one push per model step, overriding the base's `frameskip=5`:

```bash
uv run python projects/adajepa/train.py \
  dataset=isaaclab_rope env=isaaclab_rope frameskip=1
```

Set `DATASET_DIR` or override `dataset.data_path`. With 21 rows, `frameskip=1`
meets the default open-loop validation requirement; `frameskip=5` needs 26 rows.


## Finite table and scene observations

The 0.50 x 0.78 m table is centered at `(0.52, 0)`, with its top at z=0 and
legs extending to a floor 0.75 m below. A separate pedestal supports the robot.
`table_center`, `table_size`, and `table_edge_margin` jointly define the geometry,
action bounds, and scalar/batched start and goal placement. The default 5 cm
inset retains reachable XY bounds `(0.32, 0.72)` and `(-0.34, 0.34)`; sampling
reserves the full rope geometry plus approach clearance and rejects a rope that
cannot fit. The planar rope can still be pushed outside the workspace: edges
are not containment walls and off-table falling is not modeled.

Stored RGB observations use the approved scene framing at 224 x 224: eye
`(0.95, -0.50, 0.85)`, target `(0.52, -0.04, -0.25)`, vertical FOV 56 degrees.
The overview uses the same framing at 448 x 448. The whole table, including its
legs, remains inside the frame. Both views were checked locally before remote
collection. A directional key light `(0.45, 0.55, -1)` and ambient fill provide
native robot shadows; `enable_shadows=False` disables shadow rays for comparisons.
Existing datasets/checkpoints using the old camera belong to a different RGB domain.

```bash
python scripts/render_rope_rollout.py --environment-preview --seed 0 --pushes 4 --render-every 4 --out outputs/rope/scene-preview.mp4
python scripts/collect_isaaclab_rope.py --out outputs/rope/data --episodes 1000 --pushes 20 --num-envs 64
```

The preview writes scene/observation videos, a reset-frame poster, and JSON with
camera configuration, states and actions. Native collection batches worlds in
one Newton model. Padding for an incomplete batch is discarded; 20 pushes yield
21 rows per episode, with outgoing actions and a terminal zero action.

Scene camera overrides are optional. When omitted, they inherit the corresponding
observation-camera values at configuration construction, including overrides of
`camera_eye`, `camera_target` and `camera_fov`. Explicit `scene_camera_*` values
are preserved for independent preview framing.
