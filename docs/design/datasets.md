# Dataset layout

Training data is recorded trajectories, and every collection uses the same
on-disk format, LeRobot v3.0. This page is for anyone who loads, converts or
publishes a dataset.

## Collection layout

A collection is a folder with one subfolder per split.

```text
pusht_noise/
  train/           a full LeRobot v3.0 dataset
  val/             a full LeRobot v3.0 dataset
  manifest.json    split names and the sha256 of every file
  README.md
```

Each split is a self-contained dataset. Some collections have extra subsets, such as
PushObj's held-out shapes (`val_T_blur`, `val_L`, …). Train on `train` and
report on `val`.

A collection records the camera its frames come from in its manifest's `view`
(`side` when absent). Another
camera's frames of the same episodes live in a sibling collection named
`<collection>-<view>`, beside it, split by split:

```text
pushcube/
  officialtf-0/          view: side
  officialtf-0-wrist/    view: wrist, the same episodes and states
```

A collection writer refuses to overwrite an existing collection unless told
to. It builds in a hidden folder beside the output and swaps the result in
only when complete, so a failed run never leaves half a collection.

## Dataset configs

A dataset config points at the collection root with `data_path`. The shipped
configs read from `$DATASET_DIR`, as in `dataset=pusht`, which reads
`$DATASET_DIR/pusht_noise`. The loader reads the split folders as they are and
never re-splits them. `n_rollout` keeps the first n episodes of each split,
which is useful for quick runs.

A collection config's `views` stacks camera views on the channel axis, in the
named order. Each view other than the collection's own is read from its
sibling collection, which must hold the same episodes.

With `normalize_action`, actions and proprio are normalized with the mean and
std of the training split, and the val split uses the same numbers. States
stay raw. The trainer saves the statistics in every checkpoint, and planning,
resume and the decoder probe reuse them instead of recomputing.

A checkpoint from before this convention carries no statistics, and using it
on a normalized dataset fails until you name the rule it was trained with.

| Override | Statistics |
|---|---|
| `+dataset.stats_from=train` | the training split, the current rule |
| `+dataset.stats_from=train_val` | both splits, the old rule |
| `+dataset.stats_from=constants` | the fixed DINO-WM statistics, PushT only |

## Frame and feature caches

A run that decodes video for every sample is often bound by its data loader,
not the GPU. Two caches, built once beside each split, remove that cost, and
every dataset config reads them. The cache folders are hidden, so
`ja data verify` and `ja data push` leave them out of the collection.

### Frame cache

A frame cache holds every frame of a split as raw uint8 pixels in
`<split>/.frames/`, so it suits any encoder. It is large, about 150 KB per
224 px frame. Building it takes only CPU; build it on the machine you train
on.

```bash
python -m jepa_agent.data.build_cache frames $DATASET_DIR/point_maze/train $DATASET_DIR/point_maze/val
python projects/temporal-straightening/train.py ... +dataset.frame_cache=true
```

### Feature cache

Some encoders begin with a part that never trains, such as the DINOv2 backbone
under `dino` and `dino_channel`. A feature cache holds that part's output for
every frame of a split, in float16, in `<split>/.frozen_features/<name>/`.
Training then skips both the video and the backbone, and one cache serves
every encoder on the same backbone. Planning still reads pixels.

The build command composes the training config from the overrides you give
it, as a run would, so the cache matches the run you will train. It needs a
GPU and builds both splits unless `--split train` or `--split valid` names
one.

```bash
python -m jepa_agent.data.build_cache features --name dinov2_vits14_patch \
    --config-dir projects/temporal-straightening/configs --config-name train \
    model/encoder=dino dataset.data_path=$DATASET_DIR/point_maze
python projects/temporal-straightening/train.py model/encoder=dino_channel \
    dataset.data_path=$DATASET_DIR/point_maze \
    +dataset.frozen_features=dinov2_vits14_patch \
    model/head@model.heads.decoder=none model/objective=latent
```

With a feature cache alone, items carry the frozen features only. A decoder
head and the decoder probe need pixels, so attach a frame cache as well. The
TD-MPC2 trainer uses a frame cache and refuses a feature cache.

With `views`, build a frame cache for the split of every view named. A
feature cache holds one camera's features and is refused when the views name
another camera.

### Checks

Each cache records a fingerprint of its split: the episodes, the image shape
and the size, edges and recorded sha256 of each video. A dataset refuses a
cache whose fingerprint differs, so a collection re-rendered in place does not
pair with its old caches.

A run also refuses a feature cache built with another backbone, backbone
weights, token type, input size or frame transform, and warns when the cache
was encoded at another precision.

A build writes into a folder beside the cache and swaps it in when complete,
under a lock, so a killed build never leaves half a cache or blocks a rerun.
A collection cannot be replaced while one of its caches is being built.

`--skip-existing` keeps the caches that pass these checks and rebuilds the
others, so a preempted job can rerun the same command.

A data-loader worker keeps at most 64 cache files open at once;
`JEPA_CACHE_OPEN_FILES` changes the limit.

## Hugging Face Hub

Published collections live on the Hugging Face Hub, one dataset repo per
collection, named `jepa-agent/<name>`. A repo can also hold several
collections, one per folder, as `jepa-agent/ja-benchmark` does. Unreleased
collections are in private repos and load the same way.

To download a collection into `$DATASET_DIR/<name>` and verify every file,
run this command.

```bash
bin/ja data fetch <name>
```

You can also set `data_path` to `hf://<org>/<collection>@<revision>`, or to
`hf://<org>/<repo>[@<revision>]/<folder>` for a collection in a folder.
Before a folder, use a commit or a version tag such as `v1.2`, or omit the
revision for the default branch. The loader downloads just the requested
collection into the Hugging Face cache and reads it like a local folder.
The trainer records the exact commit in its checkpoints.

## Collection conversion and publishing

To convert your own trajectories, use `ja data convert`
([Command line](../cli.md#dataset-conversion) lists its options).

```bash
ja data convert mp4|frames|ogbench-cube --src <dir> --out <dir>
```

- `mp4` takes PushT-style episode videos and copies them without re-encoding.
- `frames` takes raw `.pth` frame tensors, as in point maze, two-room and DMC,
  and encodes them losslessly.
- `ogbench-cube` takes LeWM's OGBench cube file.

A `frames` source with no split of its own is split 90/10 with seed 42
(`--split-ratio`, `--split-seed`). The converter needs the FFmpeg shared
libraries (versions 4-7). Install them with your system's ffmpeg package or
`conda install ffmpeg`, or run inside the project container. The collectors,
such as `python -m jepa_agent.data.envs.dmc.collect`, write LeRobot datasets directly.

To publish a collection, run this command.

```bash
python -m jepa_agent.hub push <dir> --name <name> --license <spdx>
```

Push writes a checksum file and a short dataset card,
and uploads to a private repo unless you pass `--public`. A collection without
a license does not publish.

## Licenses

The source datasets carry these licenses.

| Source | License |
|---|---|
| mmbench2 | MIT |
| Meta-World | MIT |
| ManiSkill | Apache-2.0 |
| DINO-WM datasets (PushT, point maze, two-room) | CC BY 4.0 |
