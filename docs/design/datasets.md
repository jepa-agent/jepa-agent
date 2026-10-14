# Dataset layout design

One on-disk layout for every environment's trajectory collections, one loader
over it, a single memory-mapped file per collection so a training window never
loads a whole episode, and a path to publishing preprocessed collections on the
Hugging Face Hub. Status: proposal (2026-09), superseded in part: every
collection is now a LeRobot v3.0 dataset per split (see "What exists now" at
the end), and the parts of this note about one safetensors file are not built.

## Why now

Seven loaders under `data/envs/` (`pusht`, `tworoom`, `point_maze`, DMC, the
ManiSkill and OGBench ones over the shared collection layout of
`data/collection.py`, and the Meta-World one in #18) re-implement the same
methods: `get_seq_length`,
`get_all_actions`, `get_frames`, `load_visual_frames`, padding-aware statistics,
the per-frame-file variant. About 170 lines each, differing in file names and
in conventions that are recorded nowhere:

| env | low-dim files | frames | proprio | manifest |
|---|---|---|---|---|
| pusht | `states.pth`, `rel_actions.pth`/`abs_actions.pth`, `velocities.pth`, `seq_lengths.pkl`, `shapes.pkl` | per-episode mp4 (torchcodec) | state[:2] (+ velocities) | none; stats are module constants |
| tworoom | `states.pth`, `actions.pth`, `door_locations.pth`, `wall_locations.pth` | `obses/episode_XXX.pth` | = state | none |
| point_maze | `states.pth`, `actions.pth`, `seq_lengths.pth` | `obses/episode_XXX.pth` or one file per frame | = state | none |
| maniskill (#16) | `states.pth`, `actions.pth`, `proprio.pth`, `rewards.pth`, `seq_lengths.pth`, padded to 128/16 wide | `obses/episode_XXX.pth` | zeros(1) | `manifest.json` schema 2 |
| ogbench (mazes from mmbench2, cube from LeWM) | the maniskill layout (`data/collection.py`); cube at its real 41/5 widths | `obses/episode_XXX.pth` | zeros(1) mazes; 19-dim cube (`proprio_dims_real`) | `manifest.json` schema 2 |
| metaworld (#18) | `states.pth`, `actions.pth`, `proprios.pth`, `seq_lengths.pth` | `obses/episode_XXX.pth`, optional `obses_<cam>/`, `depths_<cam>/` | separate file | none |
| DMC tasks | `states.pth`, `actions.pth`, `seq_lengths.pth` | `obses/episode_XXXXXX.pth` | = state | `manifest.json` DMC v1 |

The conventions that differ silently: whether `action[t]` is the action taken
from frame `t` or into it; what the last real step holds; how many control
steps one frame spans; whether widths on disk are the real widths; how splits
are defined. #16 records all of these in its manifest and checks the widths
against the data on load. That is the contract to generalize.

The other pressure is access pattern. `TrajSlicerDataset` reads
`num_frames * frameskip` consecutive frames of one episode per item. Every
tensor loader answers that by `torch.load`-ing the whole episode, which is why
`point_maze` and `metaworld` grew a one-file-per-frame variant. A 224x224 RGB
frame is 150 KB; a 26-frame ManiSkill episode is 3.9 MB and a 200-step
Meta-World episode 30 MB, loaded to serve one window.

## The layout: collection v2

A collection is one environment's episodes (one task) in two files:

```
<collection>/
  manifest.json
  collection.safetensors
```

`collection.safetensors` holds every array, flat over frames, with episode
boundaries as offsets. `N` is the total number of frames across episodes.

```
states           (N, D_state)    float32   real width, no padding columns
actions          (N, D_action)   float32   outgoing (see conventions)
proprio          (N, D_proprio)  float32   absent when proprio is a state slice
rewards          (N,)            float32   optional
frames           (N, H, W, 3)    uint8     absent when frames are in a video file
episode_offsets  (E + 1,)        int64     episode e is rows [offsets[e], offsets[e+1])
```

The state dtype is declared by the manifest. Float32 is the default, but a
simulator replay master may stay float64 when downcasting would change the
restored trajectory; model-facing proprioception remains float32.

Flat rows with offsets instead of `(E, T_max, ...)` padding: no padded zeros on
disk (Meta-World episodes stop on success at anything up to 200 steps), and a
window of one episode is one contiguous slice. The file is read memory-mapped
(`safetensors.safe_open` + `get_slice`), so serving a training window touches
only the frames it needs; nothing loads an episode to read six frames of it.
The loader still exposes the padded `(E, T_max, D)` low-dim views the slicer's
fast path indexes today (they are megabytes), built at load from the offsets.

Files are sharded only when one would pass 20 GB (the Hub caps a file at 50):
`collection-00001-of-00004.safetensors` plus the index file the Hub uses for
model shards, with `episode_offsets` global. #16 keeps mmbench2's 128/16-wide
padding on disk and slices on load because the raw data came that way; the
converter drops the padding, and schema 2 collections keep their `*_dims_on_disk` and
`*_dims_real` fields until converted.

Row semantics, stated once: row `t` of an episode holds frame `t`, state `t`,
proprio `t`, the action taken from frame `t`, and the reward received on
arriving at frame `t`. So `actions` is outgoing and `rewards` incoming; the
last row's action is the boundary value and the first row's reward is zero.
Every range in the file and the manifest is half-open, `[start, stop)`, like
`episode_offsets`.

Per-episode arrays ride in the same file, so a collection can say where each
episode came from and whether it is fit to serve as an evaluation goal:

```
episode_split      (E,)   int16    index into manifest.splits
episode_seed       (E,)   int64    the collector's seed, -1 when unknown
episode_success    (E,)   bool     the env's native success criterion on the final state
episode_goal_dist  (E,)   float32  evaluate distance (state_dist) from the first state to the last
stats/<split>/<array>_mean, stats/<split>/<array>_std     per-column, per split
```

Evaluation draws goals from collections in two modes, and the arrays exist
for the first. In the final-state mode the goal is a demo's last frame, so
the demo must have succeeded and must be non-trivial, meaning the start was
not already at the goal. In the N-steps-away mode the goal is the state N
steps ahead of the start and needs neither. A collection meant for
final-state goals therefore carries `episode_success` and
`episode_goal_dist`, and the goal sampler filters on both with a distance
threshold the env supplies. The manifest names the criterion behind
`episode_success` as the env's own evaluation, never a generic proxy such as
a full-state distance (the point raised on #18), so a collection whose flag
came from something else says so.

The `stats/` tensors are per split, because a collection that mixes expert
and random regimes has a blend that describes neither. The goal sampler's
stats-only path reads the split it samples from. A loader that normalizes
over a different set of episodes recomputes from those rows.

`manifest.json`:

```json
{
  "schema_version": 3,
  "writer": "jepa_agent 0.3.0",
  "created": "2026-09-06T02:10:00+00:00",
  "env": {"name": "maniskill_pushcube", "kwargs": {"image_size": 224, "action_repeat": 2}},
  "dims": {"state": 35, "action": 7, "proprio": 1},
  "state_layout": {"qpos": [0, 9], "qvel": [9, 18], "tcp_pose": [18, 25], "goal_pos": [25, 28], "obj_pose": [28, 35]},
  "conventions": {
    "action": "outgoing",
    "action_boundary": "zero",
    "reward": "incoming",
    "control_steps_per_frame": 2,
    "proprio": {"source": "file"}
  },
  "frames": {"height": 224, "width": 224, "channels": 3, "layout": "HWC", "dtype": "uint8",
             "encoding": "raw", "views": ["frames"]},
  "splits": [
    {"name": "expert", "episodes": [0, 200], "policy": "scripted"},
    {"name": "val-expert", "episodes": [1000, 1100], "policy": "scripted"}
  ],
  "episodes": {"success": "env:maniskill_pushcube.evaluate", "goal_dist": "env:maniskill_pushcube.evaluate.state_dist"},
  "files": [
    {"path": "collection.safetensors", "episodes": [0, 1100], "bytes": 4300000000, "sha256": "…"}
  ],
  "sources": [{"split": "expert", "path": "…/expert/ms-push-cube.pt", "n_rows": 5200}],
  "license": "MIT",
  "provenance": "mmbench2 collections, converted by jepa_agent.data.envs.maniskill_convert"
}
```

What each block is for:

- `env`: the registry name and the kwargs that rebuild the wrapper this data
  was collected with. Replay tests and goal preparation construct the env
  from here, so the dataset and the env it belongs to cannot drift apart.
- `dims` and `state_layout`: the real widths and the named slices of the
  state. The task spec is the source of truth; the manifest carries a copy
  and the loader checks they agree. A collection is readable without
  importing the environment.
- `conventions.action`: `outgoing` means `action[t]` is taken from frame `t`
  and produces frame `t+1`. A converter from an `incoming` source shifts and
  records the shift.
- `conventions.action_boundary`: what the last row of an episode holds
  (`zero`, or `repeat`).
- `conventions.control_steps_per_frame`: the environment's time base, so the
  wrapper's `action_repeat` and the dataset agree by construction. #16 found
  a factor of 2 here by replaying episodes; it belongs in the file.
- `conventions.proprio.source`: `file`, `state_slice` with `[start, stop)`,
  or `zeros`. pusht, tworoom and point_maze derive proprio from the state;
  ManiSkill has none; Meta-World records it separately. One loader handles
  all three.
- `frames`: geometry, dtype, `encoding` (`raw`, `video-lossless`, `video`,
  `render`; below), `views`, and for a derived collection `derived_from` with
  the resize or render block that produced it (the two sections below). A multi-camera collection stores one tensor per view,
  `frames_<view>`, all listed here; the first is the training view.
- `splits`: named half-open episode ranges with the policy that produced
  them. Random ratio splits stay available for collections without named
  splits, seeded as today.
- `episodes`: which criterion produced `episode_success` and which distance
  produced `episode_goal_dist`, named by env and function so a reader can
  tell a native criterion from a proxy.
- `files`: every data file with its episode range, size and hash. Sharding is
  by episode range, each shard holding the same tensor names for its
  episodes and `episode_offsets` staying global, so a reader maps episode to
  shard and never opens the rest. Files are sharded only past 20 GB (the Hub
  caps a file at 50). The hash is how a local copy proves it matches the
  published one.

Checks a loader runs before serving anything: `episode_offsets` is
monotonic and ends at `N`; every array has `N` rows (or is declared absent);
`dims` match the tensors and the task spec; `state_layout` slices tile
`[0, dims.state)`; every split lies within `[0, E)`; the `frames` geometry
matches the tensor or the video stream; file hashes match when the manifest
has them. A schema 2 collection (#16 as merged) is read through an adapter
that drops the padding columns and synthesizes the missing blocks, and says
so in the log.

## The loader

One class, `EpisodeDataset(TrajDataset)` in `data/episodes.py`, replaces the
five loaders. It reads the manifest, loads the low-dim tensors, resolves
proprio from its declared source, computes statistics over valid steps only,
and exposes the attributes `TrajSlicerDataset`'s fast path already reaches
for (`states`, `actions`, `proprios`, `load_visual_frames`). Per-environment
code shrinks to a spec:

```python
@dataclass(frozen=True)
class CollectionSpec:
    env_name: str
    state_dim: int
    action_dim: int
    proprio: ProprioSource  # file | state_slice(start, stop) | zeros
    normalize: Normalize = Normalize.actions_and_proprio
    extras: tuple[str, ...] = ()  # tworoom: door_locations, wall_locations
```

Specs live next to the environment (`envs/<env>/spec.py` or on the task
object), so the dataset and the wrapper cannot disagree about widths. The
`load_<env>_slice_train_val` factories collapse into one `load_collection`
taking `data_path`, named or ratio splits, `num_hist`, `num_pred`,
`frameskip`, and per-split weights or subsample fractions, so a sweep over
the success-to-failure or expert-to-random ratio is a config change rather
than a new collection. Training deliberately mixes qualities for dynamics
coverage. Evaluation filters to successful, non-trivial episodes. The same
loader serves both through its split arguments.

Normalization policy is per collection, not per loader: actions and proprio
normalized with statistics over valid steps, states raw (the planner compares
raw states). pusht's module-level constants stay as the documented exception
until its collection carries a manifest with stored statistics; the goal
sampler that reads them keeps working through the same names.

Legacy collections (no manifest) load through one adapter per legacy layout
that synthesizes a manifest in memory and logs that it did. The adapters are
deleted when the collections are converted; nothing else in the tree knows
the old layouts.

## Frames

Frames are either the `frames` tensor in `collection.safetensors` or one video
file beside it, `frames.mkv`. The manifest's `frames.encoding` says which, and
one small interface hides the difference from the loader:

```python
class FrameStore(Protocol):
    def read(self, episode: int, frames: Sequence[int]) -> torch.Tensor:  # (n, H, W, 3) uint8
```

- `raw`: the tensor in the safetensors file, memory-mapped. Exact, no decode,
  no dependency beyond `safetensors`. The default for collections at training
  resolution (the next section says where that stops holding).
- `video-lossless`: `frames.mkv` encoded with a lossless codec (libx264rgb at
  `-qp 0`, or FFV1), decoded through `data/video_io.py`. Bit-exact after
  decode, three to five times smaller than raw, costs CPU per window. The
  form for distributing large collections on the Hub. A converter checks
  exactness against the raw tensor before it replaces it.
- `video`: lossy, as pusht's mp4s are today. The form of a compressed master
  above training resolution (next section), and of exports for visualization.
  Not a replay source on its own: #16's acceptance test depends on
  bitwise-identical frames, so a lossy collection carries a raw exact subset
  for that (next section).

So two exact forms and one lossy form with an exact sample, plus `render`
for simulated environments, where the states are the master (below). Zarr and HDF5 were considered and
declined: zarr spreads one array over many chunk files, which is the shape we
are moving away from, and HDF5 adds a dependency and a per-worker file-handle
discipline for no gain over a memory-mapped flat file.

## Resolution and compression

Raw uint8 is the right store at 224x224 and stops being one above that:

| frame | per frame | 200-step episode | 1000 episodes |
|---|---|---|---|
| 224x224 | 150 KB | 30 MB | 30 GB |
| 512x512 | 786 KB | 157 MB | 157 GB |
| 1920x1080 | 6.2 MB | 1.2 GB | 1.2 TB |

At 512 raw is a distribution problem; at 1080p it is also a training problem
(64 windows of 6 frames read 2.4 GB per step), so no memory mapping saves it.
Three rules follow.

**Store at training resolution; keep the capture resolution as a master.**
The models consume frames at the encoder's input size (224 today) after the
default transform, whatever the renderer produced. A capture-resolution master
and a training-resolution collection derived from it are two artifacts. The
derived collection is what loaders read: `raw`, memory-mapped, and exact with
respect to a recorded resize. Its manifest carries `derived_from` (the master's
Hub path or hash) and the transform (`resize`, `antialias`, `crop`) so the
derivation is reproducible; the master is never read during training.

**Masters are compressed, and lossy is acceptable.** Lossless video (FFV1, or
x264 in RGB at zero quantizer) gives three to five times on natural images and
more on flat-shaded sim renders. Above that, high-quality lossy video (AV1 or
HEVC, 4:4:4 chroma so sharp color edges in sim renders survive) gives fifty to
a hundred times and is what every large video dataset uses. Training is not
sensitive to it at those quality levels: the encoder sees frames after a
resize whose own error exceeds the codec's. Two conditions keep it honest.
Derive the training-resolution collection from the master once and never
re-encode a lossy source into another lossy store. And feed live environment
frames through the same path at planning time as dataset frames took at
training time (decode, then the default transform), so the model never sees
codec artifacts on one side only. When the master is lossy, `raw` derived
frames are still exact with respect to the master, which is all the loader
promises.

**Exactness becomes a sample, not a store property.** Replay tests today
compare every frame bitwise against the collection. With a lossy master the
collection keeps a raw subset for that, chosen to cover what the replay tests
read: the first frame and the first K steps of every episode, K posted in the
manifest, plus a fixed random sample of later frames, stored as
`frames_exact` rows with their `(episode, t)` index. A replay test compares against the subset; a decode
check confirms the master reproduces it within the codec's declared
tolerance. This is the same move as spot-checked verification anywhere else:
check a sample well rather than everything badly.

Decode has to be designed for random windows. A video decodes from its
previous keyframe, so the keyframe interval is set to the window length
(`num_frames * frameskip`) or episodes are stored as short clips, as LeRobot
does. `torchcodec` decodes on the GPU, which is what makes lossy masters
usable for training directly when a derived collection is not wanted; on CPU
it costs a core per worker. Per-frame codecs with a lossless mode (JPEG XL,
WebP) give O(1) random access at two to three times compression, a middle
option for 512-class data. The `frames.encoding` field names whichever was
chosen; the loader does not care which.

## States as the master, frames as a render cache

Every simulated environment here stores a state that determines the image.
PushT's state is the agent and block pose; point_maze's the point and goal;
two-room's the agent plus the door and wall locations that today sit in side
files; ManiSkill's the robot joints and every actor pose including the goal
markers, and #16's replay test shows that restoring a recorded state and
rendering reproduces the collection's frame bitwise; Meta-World's will be once
#18 puts the goal into the state. `AgentEnv.reset(seed, state, **params)`
is already "restore, then render". So for sim collections the frames are a
function of the states, and the layout should say so.

One method makes it a capability rather than a convention:

```python
class Renders(Protocol):
    render_spec: RenderSpec                     # view, height, width, renderer name and version
    def render_states(self, states: np.ndarray, params: Mapping[str, np.ndarray] | None = None
                      ) -> np.ndarray:          # (n, D) -> (n, H, W, 3) uint8
```

Each env implements it once from pieces it already has: the task object's
`restore` and the wrapper's frame read. `params` are the per-episode
environment parameters the AgentEnv API already feeds through `reset(**params)`,
two-room's door and wall locations being the existing case; the manifest names
which `episode_*` arrays are those parameters, so rendering an episode needs
nothing outside the collection.

Consequences for the layout:

- A fourth `frames.encoding`, `render`: the collection holds states, actions,
  per-episode parameters and a `render` block (view, geometry, renderer and
  version, and the fingerprint of the machine that produced any cached
  frames). Frames are a derived cache, materialized by `render_collection` on
  a GPU node at whatever resolution or camera a model needs. ManiSkill renders
  in milliseconds per frame, so 1100 episodes of 26 frames is minutes;
  MuJoCo is faster. The master for a sim collection is then kilobytes per
  episode, and higher resolution costs a re-render, not a re-collection.
- The Hub hosts the master and one rendered cache at training resolution for
  convenience. The cache is a `raw` collection whose manifest says
  `derived_from` the master and carries the render block.
- Loaders read a materialized cache, never render on the fly: Vulkan and EGL
  contexts in dataloader workers are exactly the fragility the env docs warn
  about.

Where it does not hold, and what to do there:

- Renderer determinism across GPUs and drivers is not guaranteed;
  rasterization, anti-aliasing and texture filtering can differ by a pixel
  value. The render block records the fingerprint, a re-rendered cache is
  checked against the exact sample, and a mismatch marks the cache as a new
  render version rather than failing: fine for training, load-bearing for the
  replay tests, which pin the version they were written against.
- The state has to be render-complete: object poses and goal markers yes,
  velocities no (they move nothing in a still frame). #16 documents the two
  ManiSkill tasks whose unobserved quantities matter for success but not for
  rendering; the same audit applies per env when it adopts `render`.
- Real-world data has no renderer, so frames stay primary there. That is why
  `raw`, `video-lossless` and `video` remain; `render` is the sim-only fast
  path, not a replacement.

## Hugging Face Hub

The Hub is file storage with versioning and access control, which is all the
layout needs. One dataset repo per collection under the lab organization,
holding the collection as-is: the manifest and the one or two data files. A
`README.md` dataset card is generated from the manifest (env, dims, splits,
license, provenance, conventions), so the card cannot drift from the data.

Loading: `data_path` accepts `hf://<org>/<collection>@<revision>`, resolved by
`huggingface_hub.snapshot_download` into the standard cache and then read like
a local directory. Configs pin the revision, a tag included, which can move;
the trainer resolves the root once and records that snapshot's commit in every
checkpoint, so a run names its data exactly. Unreleased collections live in
private repos with the same mechanism; nothing in the loader distinguishes
public from private.

What exists today: `jepa_agent/hub.py` resolves `hf://` paths for every loader,
carries the `checksums.sha256` format (one `sha256sum` line per file; paths are
relative POSIX paths inside the collection, and a file that leaves it through a
symlink is refused by the writer and the verifier alike), and is
the CLI (`python -m jepa_agent.hub`, wrapped by `scripts/fetch_data.py`): `fetch <name>` into `$DATASET_DIR/<name>` with
verification, `push <dir> --name <name> --license <spdx>` with the checksum
file and a card. Collections are named `jepa-agent-<name>` under the lab
organization. The card is a minimal one until the manifest carries the
license and provenance fields this note asks for.

Two things deliberately not adopted as the canonical format:

- The `datasets` library's Arrow tables. Useful for streaming tabular data;
  our access pattern is windows of frames from one episode, which the frame
  store serves better. A parquet export of the low-dim tensors can come later
  if anyone needs SQL-style queries over a collection.
- LeRobot's format (parquet plus mp4). It brings the visualizer and the robot
  learning ecosystem, and it is lossy. Offer it as an export
  (`scripts/export_lerobot.py`) from the exact tier, for the collections whose
  license allows redistribution; do not make it the layout we train from.

Licenses ride in the manifest and the card: mmbench2 and Meta-World are MIT,
ManiSkill Apache-2.0, the DINO-WM datasets (PushT, point maze, two-room) are
CC BY 4.0. A collection without a recorded license does not publish.

## Migration

In the order that keeps every step shippable on its own, and with each step
deleting the code it replaces:

1. #16 merges as is; its manifest is schema 2 and reads under the adapter.
2. #18 adopts the layout: the collector writes `proprio.pth` and a manifest,
   and drops the camera and depth directories nothing reads.
3. `EpisodeDataset` + `CollectionSpec` land and replace the ManiSkill and
   Meta-World loaders in the same PR.
4. Converters bring point_maze and tworoom (tensor layouts, a manifest and a
   rename) and pusht (video store, statistics into the manifest) to schema 3;
   their loaders and the legacy adapters go.
5. Converters from today's per-episode `.pth` files (including DMC v1) to the
   single safetensors file; new collections write it directly.
6. Publishing: card generation, `hf://` resolution, one public collection as
   the trial.
7. LeRobot export, when someone needs it.

Roadmap Phase 2 tracks this list.

## What exists now: LeRobot v3.0 datasets

Issue #114 moved the datasets to the LeRobot format v3.0 (many episodes per
mp4/parquet file) instead of the collection layout above; the ecosystem's
format won. It is the only layout the loaders read; the per-episode `.pth` and
mp4 layouts survive only as converter inputs and as the staging folders the
collectors write before converting. What exists:

- `jepa_agent/data/lerobot.py`: `LeRobotV3Reader`, a local v3.0 reader
  (padded per-episode tensors, lengths, sidecar fields, frame decode by
  position through one cached decoder per video file), and the converter
  `python -m jepa_agent.data.lerobot convert mp4|frames|ogbench-cube`. The mp4
  kind stream-copies PushT-family episode mp4s (timestamps snapped to the frame
  grid, every decoded frame verified); the frames kind re-encodes raw `.pth`
  layouts losslessly (`libx264rgb -qp 0`): point maze, two-room, DMC (its
  float64 replay-master states stay float64 and its collector manifest rides
  in the sidecar as `source_manifest`) and the collection writer's staging
  folders (proprio and reward columns, named splits); the ogbench-cube kind
  reads LeWM's cube HDF5 file in parallel workers. All decode through
  torchcodec, which requires FFmpeg shared libraries (versions 4-7) on the
  system (an ffmpeg package, `conda install ffmpeg`, or the project
  container).
- One complete dataset per split: adopters must not mix train and val, so the
  converter writes each split as its own v3.0 dataset in its own subfolder —
  `<out>/train/`, `<out>/val/` and any other subset (`val_T_blur`, an mmbench2
  regime, ...) each a full dataset (`meta/`, `data/`, `videos/`), with only a
  small `manifest.json` (split names, sha256 of every source file read and
  output file) and a `README.md` beside them. A frames-kind source with no
  split of its own gets one computed exactly as `split_traj_datasets` on the
  full dataset (`--split-ratio`/`--split-seed`, defaults 0.9/42), episodes in
  that split's order; each sidecar records its split name, the parent dataset
  name and the split rule, and `info.json`'s `splits` is
  `{"<its name>": "0:N"}`. Train on `train`, report on `val`.
- The loaders (`pusht`, `point_maze`, `tworoom`, `dmc`, and the collection
  loader behind `maniskill`, `ogbench` and `metaworld`) take the collection
  root and read its split folders, never re-split (`n_rollout` keeps the first
  n episodes of each split); the collection loader concatenates the named
  `train_splits`/`val_splits` folders. With `normalize_action`, both sides
  share one set of statistics over their valid rows together (a dataset
  constructed directly on one split folder normalizes with that split's own
  statistics).
- The collectors write v3: `scripts/collect_dmc.py`,
  `data/envs/metaworld_collect.py` and the mmbench2 converters stage raw
  episodes beside the output, convert them with the frames kind and remove the
  staging folder.

## Open questions

- Whether per-step success flags (Meta-World's `info["success"]`) and rewards
  are part of the layout or optional extras. Proposal: optional, declared in
  the manifest like `rewards.pth`.
- Multi-camera collections: extra `frames_<cam>/` stores with the same
  interface, or separate collections per camera. Decide when a consumer
  exists.
- The revision pin for `hf://` paths in configs: a commit hash is exact and
  unreadable, a tag is readable and movable. Proposal: tags, with the
  resolved commit recorded in every checkpoint's dataset provenance.
- Whether the goal sampler's stats-only path (pusht's module constants)
  should read statistics from the manifest for every collection, making the
  `stats stub` generic.
- The size K of the per-episode exact prefix, and the size of the random
  sample beyond it.
- The distance threshold that makes an episode non-trivial for final-state
  goals, per env.
- How much render nondeterminism across GPUs to tolerate before a cache
  counts as a new render version: bitwise, or a per-pixel tolerance.
