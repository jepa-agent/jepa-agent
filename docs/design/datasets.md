# Dataset layout

jepa-agent trains on recorded trajectories, and every collection uses the same
on-disk format, LeRobot v3.0, which is the dataset format of the LeRobot robot
learning ecosystem. A collection holds one complete dataset per split. This
page is for anyone who loads, converts or publishes a dataset.

## Collection layout

A collection is a folder with one subfolder per split.

```text
pusht_noise/
  train/           a full LeRobot v3.0 dataset
  val/             a full LeRobot v3.0 dataset
  manifest.json    split names and the sha256 of every file
  README.md
```

Each split is a self-contained dataset, so a tool that loads one split cannot
mix train and val by accident. Some collections have extra subsets, such as
PushObj's held-out shapes (`val_T_blur`, `val_L`, …). Train on `train` and
report on `val`.

A collection records the camera its frames come from in its manifest's `view`
(`side` when absent, as in collections written before it was recorded). Another
camera's frames of the same episodes live in a sibling collection named
`<collection>-<view>`, beside it, split by split:

```text
pushcube/
  officialtf-0/          view: side
  officialtf-0-wrist/    view: wrist, the same episodes and states
```

A collection writer refuses an output that already holds a collection unless
told to overwrite it, and an output that overlaps the folders it reads. It
writes into `.<name>.raw` and `.<name>.converting` beside the output and swaps
the result in only when complete, holding the lock `.<name>.lock` meanwhile, so
a failed or second run never leaves half a collection. Reports a collector
writes (`summary.json`, `episodes.jsonl`, `render.json`) are listed in the
collection's `manifest.json`.

## Dataset configs

A dataset config points at the collection root with `data_path`. The shipped
configs read from `$DATASET_DIR`, as in `dataset=pusht`, which reads
`$DATASET_DIR/pusht_noise`. The loader reads the split folders as they are and
never re-splits them. `n_rollout` keeps the first n episodes of each split,
which is useful for quick runs.

A collection config's `views` stacks camera views on the channel axis, in the
named order: the view the collection records from its own video, every other
from its sibling collection, which must record that view and hold the loaded
episodes (the same lengths and states; a render of the first n episodes serves
`n_rollout` of n or fewer).

With `normalize_action`, actions are normalized with statistics shared by the
train and val sides, or computed from the splits a collection config names in
`stats_splits`, so runs that load different splits can share one normalization.
PushT is the exception and normalizes with fixed statistics stored in its
loader.

## Frame and feature caches

A run that decodes video for every sample is often bound by its data loader,
not the GPU. Two caches, built once beside each split, remove that cost. Every
dataset config reads them: PointMaze, PushT, TwoRoom, DM Control, and the
collections of OGBench, Meta-World and ManiSkill. The cache folders are hidden,
so `ja data verify` and `ja data push` leave them out of the collection.

### Frame cache

A frame cache holds every frame of a split as raw uint8 pixels in
`<split>/.frames/`. The model sees exactly the pixels the video decodes to, so it
suits any encoder, including ones trained from scratch. It is large, about
150 KB per 224 px frame, and building it takes only CPU, so build it on the
machine you train on.

```bash
python scripts/build_cache.py frames $DATASET_DIR/point_maze/train $DATASET_DIR/point_maze/val
python projects/temporal-straightening/train.py ... +dataset.frame_cache=true
```

### Feature cache

Some encoders begin with a part that never trains, such as the DINOv2 backbone
under `dino` and `dino_channel`. A feature cache holds that part's output, the
frozen features, for every frame of a split, in float16, in
`<split>/.frozen_features/<name>/`. Items then carry the features under the
`frozen_features` key, and training skips both the video and the backbone. The
trainable part of the encoder still runs, so a projector trains on the cached
features, and one cache serves every encoder on the same backbone. The
checkpoint holds the whole encoder, so planning reads pixels as before.

The build command composes the training config from the overrides you give
it, as a run would. It encodes the frames under the run's mixed precision and
writes the features in shards of about 4 GB. A cache is shared on the Hub in a
dataset repo of its own, laid out as in the collection, so a download into the
collection's root puts it beside the splits.

```bash
python scripts/build_cache.py features --name dinov2_vits14_patch \
    dataset=point_maze model/encoder=dino dataset.data_path=$DATASET_DIR/point_maze
python projects/temporal-straightening/train.py ... model/encoder=dino_channel \
    +dataset.frozen_features=dinov2_vits14_patch \
    model/head@model.heads.decoder=none model/objective=latent
```

With a feature cache alone, items carry the frozen features only. Attach a
frame cache too and they carry both, the features under `frozen_features` and
the frames under `visual`, each read from its cache. A decoder head and the
decoder probe need pixels, so they need that pair and refuse a dataset that
serves features without frames. The TD-MPC2 trainer reads frames only: it uses a
frame cache and refuses a feature cache.

A collection read with several camera views (`views`) reads each view's frames
from that view's own collection, so build a frame cache for every view's split.
A feature cache holds one camera's frozen features, so a dataset refuses one when
its views name another camera, and `scripts/build_cache.py features` refuses to
build one with such views.

### Checks

Each cache records a fingerprint of its split, made of these parts:

- the split name, and every episode's source index and length;
- the image shape, and where each episode's frames sit in its video (file,
  first timestamp, frame rate);
- each video file's size and the hash of its first and last 64 KB, where a
  video keeps its container header and index.

A dataset refuses a cache whose fingerprint differs from its split's, so a
collection re-rendered in place does not pair with its old caches. Computing the
fingerprint takes about a second per split, once, when a run opens its caches.
It misses an edit that keeps a video's size and its first and last 64 KB;
`ja data verify` hashes whole files and catches that.

A run and the decoder probe also refuse a feature cache built with another
backbone, backbone weights, token type, input size or frame transform. They check
it against the encoder after any checkpoint is loaded, and warn when the cache
was encoded at another precision.

A build writes into a private temporary folder and renames it into place when
complete. A lock keeps a second build of the same cache out; the system
releases it when its process ends, so a killed build never blocks a rerun. An
overwrite replaces the old cache only once the new one is done, and puts it
back if the swap fails. A run that finds its cache rebuilt while in use stops
rather than mix files of two builds. `--skip-existing` keeps caches that still
pass these checks and rebuilds stale ones, so a preempted job can rerun the same
command.

## Hugging Face Hub

Published collections live on the Hugging Face Hub, one dataset repo per
collection, named `agentic-learning-ai-lab/jepa-agent-<name>`. Unreleased
collections are in private repos and load the same way.

To download a collection into `$DATASET_DIR/<name>` and verify every file,
run this command.

```bash
bin/ja data fetch <name>
```

You can also skip the download step and set `data_path` to
`hf://<org>/<collection>@<revision>`. The loader downloads that revision into
the Hugging Face cache and reads it like a local folder. A tag can later move
to another commit, so the JEPA trainer records the exact commit in its checkpoints
and a run names the data it trained on.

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
such as `scripts/collect_dmc.py`, write LeRobot datasets directly.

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
