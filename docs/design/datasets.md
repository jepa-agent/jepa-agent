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
