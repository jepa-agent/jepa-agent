# Dataset layout design

One on-disk layout for every environment's trajectory collections, one loader
over it, a single memory-mapped file per collection so a training window never
loads a whole episode, and a path to publishing preprocessed collections on the
Hugging Face Hub. Status: proposal (2026-09). The ManiSkill collection layout
from #16 is the starting point; nothing else here is built.

## Why now

Five loaders under `data/envs/` (`pusht`, `tworoom`, `point_maze`, and the
ManiSkill and Meta-World ones in #16 and #18) each re-implement the same
methods: `get_seq_length`, `get_all_actions`, `get_frames`,
`load_visual_frames`, padding-aware statistics, the per-frame-file variant.
About 170 lines each, differing in file names and in conventions that are
recorded nowhere:

| env | low-dim files | frames | proprio | manifest |
|---|---|---|---|---|
| pusht | `states.pth`, `rel_actions.pth`/`abs_actions.pth`, `velocities.pth`, `seq_lengths.pkl`, `shapes.pkl` | per-episode mp4 (torchcodec) | state[:2] (+ velocities) | none; stats are module constants |
| tworoom | `states.pth`, `actions.pth`, `door_locations.pth`, `wall_locations.pth` | `obses/episode_XXX.pth` | = state | none |
| point_maze | `states.pth`, `actions.pth`, `seq_lengths.pth` | `obses/episode_XXX.pth` or one file per frame | = state | none |
| maniskill (#16) | `states.pth`, `actions.pth`, `proprio.pth`, `rewards.pth`, `seq_lengths.pth`, padded to 128/16 wide | `obses/episode_XXX.pth` | zeros(1) | `manifest.json` schema 2 |
| metaworld (#18) | `states.pth`, `actions.pth`, `proprios.pth`, `seq_lengths.pth` | `obses/episode_XXX.pth`, optional `obses_<cam>/`, `depths_<cam>/` | separate file | none |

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

Optional per-episode arrays ride in the same file, so a collection can say
where each episode came from without a side table:

```
episode_split    (E,)   int16    index into manifest.splits
episode_seed     (E,)   int64    the collector's seed, -1 when unknown
episode_success  (E,)   bool     the source policy's own success flag
stats/<array>_mean, stats/<array>_std              per-column over all rows
```

The `stats/` tensors are what the goal sampler's stats-only path reads
instead of module constants; a loader that normalizes over a split recomputes
from that split's rows and ignores them.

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
- `frames`: geometry, dtype, `encoding` (`raw`, `video-lossless`, `video`;
  below) and `views`. A multi-camera collection stores one tensor per view,
  `frames_<view>`, all listed here; the first is the training view.
- `splits`: named half-open episode ranges with the policy that produced
  them. Random ratio splits stay available for collections without named
  splits, seeded as today.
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
    proprio: ProprioSource           # file | state_slice(start, stop) | zeros
    normalize: Normalize = Normalize.actions_and_proprio
    extras: tuple[str, ...] = ()     # tworoom: door_locations, wall_locations
```

Specs live next to the environment (`envs/<env>/spec.py` or on the task
object), so the dataset and the wrapper cannot disagree about widths. The
`load_<env>_slice_train_val` factories collapse into one `load_collection`
taking `data_path`, named or ratio splits, `num_hist`, `num_pred`,
`frameskip`.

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
file beside it, `frames.mkv`. The manifest's `image.encoding` says which, and
one small interface hides the difference from the loader:

```python
class FrameStore(Protocol):
    def read(self, episode: int, frames: Sequence[int]) -> torch.Tensor:  # (n, H, W, 3) uint8
```

- `raw`: the tensor in the safetensors file, memory-mapped. Exact, no decode,
  no dependency beyond `safetensors`. The default for anything that lives on
  the cluster.
- `video-lossless`: `frames.mkv` encoded with a lossless codec (libx264rgb at
  `-qp 0`, or FFV1), decoded through `data/video_io.py`. Bit-exact after
  decode, three to five times smaller than raw, costs CPU per window. The
  form for distributing large collections on the Hub. A converter checks
  exactness against the raw tensor before it replaces it.
- `video`: lossy, as pusht's mp4s are today. An export for visualization and
  size-constrained sharing, never a training or replay source for an
  environment that has a replay test: #16's acceptance test depends on
  bitwise-identical frames, and lossy frames would pass a wrong wrapper and
  fail a right one.

So two exact forms and one lossy export. Zarr and HDF5 were considered and
declined: zarr spreads one array over many chunk files, which is the shape we
are moving away from, and HDF5 adds a dependency and a per-worker file-handle
discipline for no gain over a memory-mapped flat file.

## Hugging Face Hub

The Hub is file storage with versioning and access control, which is all the
layout needs. One dataset repo per collection under the lab organization,
holding the collection as-is: the manifest and the one or two data files. A
`README.md` dataset card is generated from the manifest (env, dims, splits,
license, provenance, conventions), so the card cannot drift from the data.

Loading: `data_path` accepts `hf://<org>/<collection>@<revision>`, resolved by
`huggingface_hub.snapshot_download` into the standard cache and then read like
a local directory. Configs pin the revision; a training run's config then
names its data exactly. Unreleased collections live in private repos with the
same mechanism; nothing in the loader distinguishes public from private.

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
ManiSkill Apache-2.0, the PushT data descends from DINO-WM (MIT). A collection
without a recorded license does not publish.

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
5. Converters from today's per-episode `.pth` files to the single
   safetensors file; new collections write it directly.
6. Publishing: card generation, `hf://` resolution, one public collection as
   the trial.
7. LeRobot export, when someone needs it.

Roadmap Phase 2 tracks this list.

## Open questions

- Whether per-step success flags (Meta-World's `info["success"]`) and rewards
  are part of the layout or optional extras. Proposal: optional, declared in
  the manifest like `rewards.pth`.
- Multi-camera collections: extra `frames_<cam>/` stores with the same
  interface, or separate collections per camera. Decide when a consumer
  exists.
- The revision pin for `hf://` paths in configs: a commit hash is exact and
  unreadable, a tag is readable and movable. Proposal: tags, with the
  resolved hash written into the run's config at load.
- Whether the goal sampler's stats-only path (pusht's module constants)
  should read statistics from the manifest for every collection, making the
  `stats stub` generic.
