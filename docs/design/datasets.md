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

## Dataset configs

A dataset config points at the collection root with `data_path`. The shipped
configs read from `$DATASET_DIR`, as in `dataset=pusht`, which reads
`$DATASET_DIR/pusht_noise`. The loader reads the split folders as they are and
never re-splits them. `n_rollout` keeps the first n episodes of each split,
which is useful for quick runs.

With `normalize_action`, actions and proprio are normalized with the mean and
std of the training split, and the val split uses the same numbers, so val is
held out of them. The trainer saves the statistics in every checkpoint, and
planning, resume and the decoder probe hand them back to the loader as
`norm_stats` instead of recomputing them; a loader that normalizes also computes
its own and warns when they no longer match (a config with `normalize_action:
false` adopts the checkpoint's without that check). The `segments` task source
builds no dataset and takes the checkpoint's statistics directly, falling back to
the PushT constants. The model never stores them. Checkpoints from before
this convention carry none, and planning, resuming or probing one on a
normalized dataset refuses to guess: pass `+dataset.stats_from=train_val`, the
old rule over both splits, or `+dataset.stats_from=constants` for PushT, which
used fixed statistics from DINO-WM (`+dataset.stats_from=train` opts into the
new rule). States stay raw.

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
