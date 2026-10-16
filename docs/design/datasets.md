# Dataset layout

Every trajectory collection in jepa-agent is stored as LeRobot v3.0 datasets,
one complete dataset per split, and the loaders read only this layout. The
older per-episode `.pth` and mp4 layouts survive as converter inputs and as the
staging folders that the collectors write before they convert.

## Collection layout

A collection root holds one v3.0 dataset per split, each in its own subfolder.
Adopters must not mix train and val, so every split is a full dataset with its
own `meta/`, `data/` and `videos/`. The subfolders are `<out>/train/`,
`<out>/val/` and any other subset, such as `val_T_blur` or an mmbench2 regime.

Beside the split folders sit only a small `manifest.json` and a `README.md`.
The manifest lists the split names and the sha256 of every source file read
and every output file written. Train on `train` and report on `val`.

Each split dataset has a sidecar that records its split name, the name of the
parent dataset and the split rule. Its `info.json` has
`{"<its name>": "0:N"}` as `splits`, which is true for that dataset alone.

## Reader and loaders

`jepa_agent/data/lerobot.py` holds `LeRobotV3Reader`, a reader for local v3.0
datasets. It returns padded per-episode tensors, episode lengths and sidecar
fields, and decodes frames by position through one cached decoder per video
file.

The loaders take the collection root and read its split folders. They are
`pusht`, `point_maze`, `tworoom`, `dmc`, and the collection loader behind
`maniskill`, `ogbench` and `metaworld`. The loaders never re-split, and
`n_rollout` keeps the first n episodes of each split. The collection loader
concatenates the folders named in `train_splits` and `val_splits`.

With `normalize_action`, the train and val sides share one set of statistics,
computed over their valid rows together. A dataset constructed directly on one
split folder normalizes with that split's own statistics. PushT is the
exception and normalizes with the fixed module constants `ACTION_MEAN` and
`ACTION_STD` instead.

## Converter

`python -m jepa_agent.data.lerobot convert mp4|frames|ogbench-cube` converts a
source collection. Each kind reads a different source layout.

- **mp4** stream-copies PushT-family episode mp4s, snaps their timestamps to
  the frame grid and verifies every decoded frame.
- **frames** re-encodes raw `.pth` layouts losslessly with `libx264rgb -qp 0`.
  It handles point maze, two-room and DMC, and the staging folders of the
  collection writer with their proprio and reward columns and named splits.
  DMC's float64 replay-master states stay float64, and its collector manifest
  goes into the sidecar as `source_manifest`.
- **ogbench-cube** reads LeWM's cube HDF5 file in parallel workers.

All kinds decode through torchcodec, which needs the FFmpeg shared libraries
(versions 4-7) on the system. You can install them with an ffmpeg package or
`conda install ffmpeg`, or use the project container.

A frames-kind source with no split of its own gets one computed exactly as
`split_traj_datasets` computes it on the full dataset. The ratio and seed are
`--split-ratio` and `--split-seed`, with defaults 0.9 and 42, and episodes keep
that split's order.

## Collectors

The collectors write v3 datasets. `scripts/collect_dmc.py`,
`data/envs/metaworld_collect.py` and the mmbench2 converters stage raw episodes
beside the output. They convert the staging folder with the frames kind and
then remove it.

## Hugging Face Hub

Each published collection is one dataset repo, `jepa-agent-<name>`, under the
lab organization. The Hub provides file storage, versioning and access control.
Unreleased collections live in private repos, and the loader treats public and
private repos the same way.

### Hub paths

`data_path` accepts `hf://<org>/<collection>@<revision>`. `jepa_agent/hub.py`
resolves it with `huggingface_hub.snapshot_download` into the standard cache,
and the loader then reads it like a local directory. Configs pin a revision,
and a tag used as a revision can move. The trainer therefore resolves the root
once and records that snapshot's commit in every checkpoint, so a run names its
data exactly.

### Hub CLI

The CLI is `python -m jepa_agent.hub`, which `scripts/fetch_data.py` wraps.

- `fetch <name>` downloads a collection into `$DATASET_DIR/<name>` and
  verifies it.
- `push <dir> --name <name> --license <spdx>` uploads a collection with its
  checksum file and a card.

`checksums.sha256` has one `sha256sum` line per file. Its paths are relative
POSIX paths inside the collection. The writer and the verifier both refuse a
file that leaves the collection through a symlink. Push generates a minimal
card that names the collection and shows how to load or fetch it.

### Licenses

Push requires a license, so a collection without one does not publish. The
sources are licensed as follows.

| Source | License |
|---|---|
| mmbench2 | MIT |
| Meta-World | MIT |
| ManiSkill | Apache-2.0 |
| DINO-WM datasets (PushT, point maze, two-room) | CC BY 4.0 |
