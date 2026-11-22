# Native-cable data preview

`scripts/collect_isaaclab_rope.py` collects RGB/action episodes from Isaac Lab's
native cable example with a Franka Panda and fixed push stick. This is the
experimental **native cable with MJWarp/VBD proxy coupling**, separate from the
planar-chain [`isaaclab_rope` environment](rope.md). Its states and dynamics are
not interchangeable with that environment's datasets.

## Runtime

Generation requires CUDA, Python 3.12 and an existing Isaac Lab development
runtime exposing `FrankaCableCameraEnvCfg`, native `CableObject`, the proxy
coupler and kit-less Newton Warp cameras. The reviewed run used Isaac Lab source
`db14234cc1421f96d7ebecae0c0533e174300844` with local modifications, Isaac Lab
metadata version 37.0.0, Newton 1.7.0.dev0, Warp 1.17.0 and Torch 2.11.0+cu130.
This is a tested development-runtime snapshot, not a compatibility claim for
the repository's pinned Isaac Lab 3.0 extra. The collector records versions and
hashes its collector, sampler/contract and drag modules, plus the upstream cable
config it actually imports.

Use that development runtime's Python, rather than syncing the project's
`envs-isaaclab` extra into it. Install this package and the preview's small IO
extra there, with `ISAACLAB_PYTHON` pointing to its interpreter:

```bash
uv pip install --python "$ISAACLAB_PYTHON" -e '.[rope-preview]'
"$ISAACLAB_PYTHON" scripts/collect_isaaclab_rope.py \
  --out "$DATASET_DIR/rope-preview" --episodes 32 --pushes 20 --seed 42
```

The equivalent installed-wheel entry point is
`python -m jepa_agent.envs.isaaclab.cable_preview.collect`. `--help` and the CPU
validator do not import the simulator. Generation uses `cuda:0` (respecting
`CUDA_VISIBLE_DEVICES`) and permits 1–32 simultaneous episodes. Use fresh output
directories for additional batches; existing output is never removed or resumed.
A failed run retains its partial output and has no finished manifest.

## Push and recording boundary

One four-dimensional action is `[x_start, y_start, x_end, y_end]` in local XY
metres. The bounded sampler chooses a start clear of every rope segment, aims
through an interior rope point and stays inside the calibrated workspace.
It biases directions inward when the rope centroid moves away from the table
centre. Sampling exhaustion and nonfinite solver states fail loudly; misses
are retained, rather than filtered out.

Each push executes approach, descend, sweep, retract, return home and settle.
There are 20 complete pushes and **21** observations in a default episode.
The robot executes no action for the final zero row. Primitive phases share
timing across the native batch, so effective travel speed and duration depend
on the batch's longest path. Stored simulated timestamps, not playback FPS,
define the time base. Changing the batch size can change trajectories.

The 0.26 m rope has 12 segments. Contact sweeps run at 0.04 m/s; the tool tip
returns home before each boundary observation. Exact robot positions and
velocities are retained as proprioception. Diagnostic video samples the
single fixed scene view at 10 fps, plus boundary snapshots. This camera shows
the rope workspace, push tool and nearby robot arm from an oblique angle, at
`(1.15, -0.85, 0.9)` m looking toward `(0.42, 0, 0.18)` m. The overhead sensor is
disabled; observations, PNGs and 224×224 video frames all come from the fixed
scene camera, with a forced refresh at each recorded boundary.

## Preview physics and limitations

The preview has zero torsional stiffness and explicit viscous drag with linear
rate 20/s and angular rate 200/s. These settings reduce idle rolling; they are
part of the recorded dynamics, not real-rope system identification. Each start
settles for 20 simulated seconds, followed by a five-second rest probe. A start
moving 2 mm or more in that probe rejects the batch before recording.

`collision_detected` means a sampled narrow-phase **stick–cable collision
candidate**, not a measured force or impulse. The coupled solver does not
support the standard contact-force sensor. Rope motion is reported separately
as symmetric unsquared Chamfer distance between pre/post-push segment centres.
Post-push home-tip error is also recorded. Reset/replay equivalence has not been
certified, and this preview is not a registered planning environment or a final
LeRobot training collection.

## Files and offline validation

Each `episodes/NNN/` contains a diagnostic `rollout.mp4`, `trajectory.npz`,
`metadata.json`, `initial.png`, `final.png` and `frame_00.png` through the final
boundary frame. NumPy loads these arrays with `allow_pickle=False`:

| Array | Shape for 20 pushes | Meaning |
|---|---|---|
| `frames` | `(21,224,224,3)` uint8 | RGB observations |
| `actions` | `(21,4)` float32 | Outgoing XY push endpoints; final row zero |
| `states` | `(21,174)` float32 | Segment poses (84), segment velocities (72), robot joint positions (9) and velocities (9) |
| `proprio` | `(21,18)` float32 | Actual robot joint positions and velocities |
| `timestamps_s` | `(21,)` | Increasing simulated seconds, starting at zero |

`isaaclab-rope-preview-v2` identifies the fixed-scene-only camera contract. The
validator rejects older overhead/two-view batches rather than treating those
images as fixed-scene observations.

Segment poses use `(x,y,z,qx,qy,qz,qw)` and environment-local positions;
velocities are linear XYZ followed by angular XYZ in world axes. `manifest.json`
is published only after videos are closed and all episodes are exported.
`scene_config.json` records the concrete scene and control configuration.

The validation tool needs only the `rope-preview` extra and system `ffprobe`, not
Isaac Lab or a GPU. Validate every trajectory and decode every video first:

```bash
uv run --extra rope-preview python -m jepa_agent.envs.isaaclab.cable_preview.validate \
  --data "$DATASET_DIR/rope-preview"
```

Validation writes `qa.json`, a `trajectories.zip` with numeric/RGB trajectories
and metadata (without diagnostic videos), and `checksums.json`. It checks row
alignment, terminal zeros, finite arrays, normalized quaternions, actions,
timestamps, metric consistency, exact PNG/NPZ image agreement, episode metadata
against the manifest, stale-image indicators and decoded video counts.
Off-table boundary states are reported rather than silently discarded. Checksum
generation is an integrity record; it does not certify replay or model quality.
