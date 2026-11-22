# Rope training data

`scripts/collect_isaaclab_rope.py` drives the registered `isaaclab_rope` AgentEnv
and writes LeRobot v3.0 `train/` and `val/` datasets with `CollectionWriter`.
The robot, planar articulated rope, workspace, push controller, state restoration
and RGB observations are the same ones used by [planning and evaluation](rope.md).
This collects the FR3 planar-chain task; it does not collect native `CableObject`
dynamics. Historical native-cable preview files are incompatible with this loader.

## Collect

Use Python 3.12, CUDA, and the repository's pinned Isaac Lab 3.0 extra:

```bash
uv sync --python 3.12 --extra envs-isaaclab --extra train
uv run python scripts/collect_isaaclab_rope.py \
  --out "$DATASET_DIR/isaaclab_rope" --episodes 32 --pushes 20 --seed 42
```

The installed-wheel entry point is
`python -m jepa_agent.data.envs.isaaclab_rope_collect`.
No locally modified Isaac Lab checkout is required. At least two episodes are
required so both splits are nonempty. The default batch has 26 training and six
validation episodes. A seeded permutation assigns whole episodes, with disjoint
seeds `42..73`; frames from one episode never cross splits.

The destination and its `.<name>.raw` / `.<name>.converting` staging siblings and `.<name>.collecting` claim must
be absent. The exclusive claim prevents simultaneous collectors from sharing an output. A killed process may leave its claim. Interrupted staging is preserved: inspect it or choose a fresh output
path. The shared converter publishes the destination after collection and
conversion finish. The standard root `manifest.json` fingerprints converted
files, and `checksums.sha256` supports `ja data verify` and `ja data push`.

## Observations, actions and time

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

Collection and planning share the fixed workspace camera in `RopeSceneConfig`:
eye `(1.15, -0.85, 0.9)` m, target `(0.42, 0, 0.18)` m, vertical FOV 45°.
Only the observation camera is instantiated; collection creates no wrist or
overhead camera. Runtime versions and hashes of the collector, task, scene,
configuration and arm code are captured before simulation starts.

## Verify and load

```bash
bin/ja data verify "$DATASET_DIR/isaaclab_rope"
```

Train using `dataset=isaaclab_rope env=isaaclab_rope` and set `DATASET_DIR`, or
override `dataset.data_path`. The dataset config binds the shared collection
loader to the registered env's state/action/proprio widths and train/val
normalization. Stored pose states can be passed to `env.reset` for planning. The GPU smoke
reproduced the initial state and RGB pixels exactly, but four resets followed by
the stored first action differed from the recorded next state by 0.62–4.26 mm
symmetric Chamfer distance (4.03 mm spread between replays). Pose restoration
therefore does **not** certify exact next-transition replay. The state omits
velocities and solver internals, and GPU/contact dynamics may vary; see the
[environment limitations](rope.md). Format compatibility does not imply
real-rope calibration or native-cable dynamics.
