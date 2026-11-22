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

Collection, planning and evaluation use the same fixed workspace view from
`RopeSceneConfig`: eye `(1.15, -0.85, 0.9)` m, target `(0.42, 0, 0.18)` m,
vertical FOV 45°. This framing keeps the rope workspace, push tool and nearby
arm visible. Collection instantiates no wrist or overhead camera.

These defaults replace eye `(1.35, -0.75, 1.0)`, target `(0.5, 0, 0.02)` and
26° FOV. Images, datasets, videos and trained models from that earlier camera
are not interchangeable with the new observations. Regenerate old-camera data
and retrain, or explicitly restore all three old camera settings when using an
old model. Existing external collections and checkpoints have not been audited
for their camera settings; compatibility must be checked from their provenance.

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

`scripts/collect_isaaclab_rope.py` drives the registered `isaaclab_rope` AgentEnv
and writes LeRobot v3.0 `train/` and `val/` datasets with `CollectionWriter`.
The robot, planar articulated rope, workspace, push controller, state restoration
and RGB observations are the same ones used by planning and evaluation.
This collects the FR3 planar-chain task; it does not collect native `CableObject`
dynamics. Historical native-cable preview files are incompatible with this loader.

### Collect

Use Python 3.12, CUDA, and the repository's pinned Isaac Lab 3.0 extra:

```bash
uv sync --python 3.12 --extra envs-isaaclab --extra train
uv run python scripts/collect_isaaclab_rope.py \
  --out "$DATASET_DIR/isaaclab_rope" --episodes 32 --pushes 20 --seed 42
```

The installed-wheel entry point is
`python -m jepa_agent.data.envs.isaaclab_rope_collect`.
No locally modified Isaac Lab checkout is required. At least two episodes are
required so both splits are nonempty. The default batch has 29 training and three
validation episodes. A seeded permutation assigns whole episodes, with disjoint
episode seeds `42..73`; frames from one episode never cross splits. For each
episode, `SeedSequence(episode_seed).spawn(2)` creates independent streams for
start placement and push sampling. The start child generates the seed passed to
`sample_random_start_state` and `reset`; the action child seeds the push RNG.

The destination, its `.<name>.raw` / `.<name>.converting` staging siblings and
`.<name>.collecting` claim must be absent. The exclusive claim prevents two
collectors from deleting each other's staging through the shared writer. An
interrupted run preserves its data; inspect it or choose a fresh output path.
After confirming that no collector is running, use `rmdir` on a stale empty
claim. Do not remove the claim of an active collector.

The shared converter publishes the destination after collection and conversion
finish. The root `manifest.json` fingerprints converted files;
`checksums.sha256` supports `ja data verify` and `ja data push`. Checksums are
written immediately after publication. If interrupted between those steps, the
complete converted dataset remains at the destination. Recover without collecting
again, after confirming no collector is active:

```bash
bin/ja data checksum "$DATASET_DIR/isaaclab_rope"
bin/ja data verify "$DATASET_DIR/isaaclab_rope"
```

### Observations, actions and time

Twenty pushes yield **21** observation rows. Each outgoing action is
`[x_start, y_start, x_end, y_end]` in metres, sampled from the current rope state
by `env.sample_random_action`. The sampler uses the registered workspace and
checks clearance against the rope. It is a geometric contact policy, not a
contact-force measurement or a guarantee that every push moves the rope.
Misses are retained. No terminal padding action is executed.

| Column | Shape per row | Meaning |
| --- | --- | --- |
| `observation.image` | `224×224×3` | Exact `obs["visual"]`, losslessly encoded |
| `observation.state` | `84` | 12 segment poses, XYZ + XYZW, matching `env.reset` |
| `observation.proprio` | `1` | Registered env's zero placeholder at the homed boundary |
| `action` | `4` | Outgoing push; terminal row is zero |
| `reward` | scalar | Zero, because collection has no goal |

One frame is one completed approach–sweep–retract–home–settle primitive. Playback
and LeRobot timestamps use **1 push per second** as an indexing convention;
these timestamps do not measure elapsed simulated time. Physical duration varies
with the path. Physics FPS, substeps, speeds and settle frames are recorded in
the scene configuration carried in each split's source metadata.

RGB uses the [observation camera](#observation-camera) described above.
Runtime versions and hashes of the collector and all Python modules in the
Isaac Lab scene/task package are captured before simulation starts.

### Verify and load

```bash
bin/ja data verify "$DATASET_DIR/isaaclab_rope"
```

Train with one push per model step, overriding the training base's
`frameskip=5` default:

```bash
uv run python projects/adajepa/train.py \
  dataset=isaaclab_rope env=isaaclab_rope frameskip=1
```

Set `DATASET_DIR` or override `dataset.data_path`. A default 20-push episode has
21 rows; `frameskip=5` both groups five pushes into a model step and fails the
default open-loop validation requirement of 26 rows. With `frameskip=1` the
required six rows fit.
 The dataset config binds the shared collection
loader to the registered env's state/action/proprio widths and train/val
normalization. Stored pose states can be passed to `env.reset` for planning.
The GPU smoke
reproduced the initial state and RGB pixels exactly, but four resets followed by
the stored first action differed from the recorded next state by 0.67–3.09 mm
symmetric Chamfer distance. The maximum pairwise distance between replayed
outcomes was 2.80 mm, a separate replay-to-replay metric rather than the range
of errors relative to the recorded outcome. Pose restoration
therefore does **not** certify exact next-transition replay. The state omits
velocities and solver internals, and GPU/contact dynamics may vary; see the
environment limitations above. Format compatibility does not imply
real-rope calibration or native-cable dynamics.
