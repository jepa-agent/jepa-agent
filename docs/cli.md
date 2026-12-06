# Command line

`bin/ja` is the command-line entry point to jepa-agent. It submits Slurm jobs,
moves datasets and models to and from the Hugging Face Hub, runs planning
benchmarks and checks your setup. It works from any directory. To call it as
`ja`, link it into a directory on your PATH:

```bash
mkdir -p ~/.local/bin && ln -s "$(pwd)/bin/ja" ~/.local/bin/ja
```

`ja help` lists the subcommands. All of them except `submit` and `doctor` run
Python from the checkout's `.venv`. On a cluster the first `ja submit` builds
that venv. On your own machine, run `uv sync`, and add `--extra train` for
model export and dataset conversion.

| Command | What it does | Typical use |
|---|---|---|
| [`ja submit`](#job-submission) | Runs a command, a sweep or a commands file as a Slurm job | `ja submit --gres=gpu:1 -- python projects/adajepa/train.py` |
| [`ja data fetch`](#hub-datasets) | Downloads a published dataset into `$DATASET_DIR` and verifies it | `ja data fetch <name>` |
| [`ja data verify`](#hub-datasets) | Checks a local dataset against its checksums | `ja data verify <dir>` |
| [`ja data push`](#hub-datasets) | Publishes a local dataset to the Hub, privately by default | `ja data push <dir> --name <name> --license cc-by-4.0` |
| [`ja data convert`](#dataset-conversion) | Converts a dataset in an older layout to LeRobot v3 | `ja data convert frames --src <dir> --out <dir>` |
| [`ja model export`](#hub-models) | Exports a checkpoint's weights for publishing | `ja model export <checkpoint> <out_dir>` |
| [`ja model push`](#hub-models) | Publishes an exported model to the Hub, privately by default | `ja model push <out_dir> --name <name> --license mit` |
| [`ja model fetch`](#hub-models) | Downloads a published model and verifies it | `ja model fetch <name>` |
| [`ja bench run`](#benchmarks) | Runs a planning benchmark suite over its seeds | `ja bench run benchmarks/v0.1/pointmaze-cem.yaml` |
| [`ja bench table`](#benchmarks) | Builds the results table of a finished run | `ja bench table <manifest>` |
| [`ja doctor`](#setup-checks) | Checks the checkout, venv, container image and cluster setup | `ja doctor` |

## Job submission

`ja submit` runs a command as a Slurm job. Run it on the cluster login node
after `source env.sh`.

```text
ja submit [submit options] [sbatch options] -- command [args...]
ja submit --commands FILE [submit options] [sbatch options]
```

Options that `submit` does not know go to `sbatch` unchanged, such as
`--gres=gpu:1` or `-t 4:00:00`. The command runs in the container image with
the checkout's `.venv`, and relative paths resolve from the checkout.

| Option | Meaning | Default |
| --- | --- | --- |
| `--sweep` | Expand each comma list in `key=a,b` arguments into every combination, one array task each. `key=[a,b]` and quoted values such as `'b="x,y"'` stay single values. | off |
| `--commands FILE` | Run each line of `FILE` as one array task. Blank lines and `#` comments are skipped. | none |
| `--max-parallel N` | Run at most `N` array tasks at once. | no cap |
| `--dry-run` | Print the `sbatch` calls without submitting. | off |
| `--output PATH` | Slurm log path. Put `%`-patterns in the file name only. | `outputs/slurm/%x-%j.out`, or `%x-%A_%a.out` for an array |

When the venv or the image is missing or out of date, `submit` first submits a
short CPU prep job and makes your job wait for it
([Job preparation](cluster.md#job-preparation)).

```bash
bin/ja submit --sweep --gres=gpu:1 -t 2:00:00 -- \
    python projects/adajepa/train.py seed=0,1,2 training.batch_size=32,64
```

This submits one array of six tasks.

## Hub datasets

`ja data` fetches, checks and publishes dataset collections on the Hugging Face
Hub. Collection `<name>` is the dataset repo
`agentic-learning-ai-lab/jepa-agent-<name>`, which holds a `checksums.sha256`
file.

```text
ja data fetch <name> [<name> ...] [--dest DIR] [--revision REV] [--repo ID] [--allow-unverified]
ja data verify <dir>
ja data checksum <dir>
ja data push <dir> --name NAME --license ID [--public] [--repo ID] [--message MSG]
```

- `fetch` downloads each collection into `<dest>/<name>` and checks it against
  its checksums before it replaces an older copy.
- `verify` prints each problem it finds, then `ok` or a problem count. It exits
  non-zero if it finds a problem.
- `checksum` writes `checksums.sha256` for a local collection.
- `push` writes the checksums, adds a short dataset card if the directory has
  none, and uploads the directory. Files in the Hub repo that are not in the
  directory are deleted.

| Option | Meaning | Default |
| --- | --- | --- |
| `--dest DIR` | `fetch`: directory that receives `<name>/`. | `$DATASET_DIR`, else `data/` |
| `--revision REV` | `fetch`: Hub tag or commit to download. | latest |
| `--repo ID` | `fetch`, `push`: repo id, when it is not `agentic-learning-ai-lab/jepa-agent-<name>`. `fetch` takes it with one name only. | from the name |
| `--allow-unverified` | `fetch`: accept a repo that has no `checksums.sha256`. | off |
| `--name NAME` | `push`: collection name. Required. | none |
| `--license ID` | `push`: Hub license id, such as `cc-by-4.0`. Required. | none |
| `--public` | `push`: create a public repo. Required to push to an existing public repo. | private |
| `--message MSG` | `push`: commit message on the Hub. | `<name>: upload` |

```bash
bin/ja data fetch point_maze
```

This downloads `agentic-learning-ai-lab/jepa-agent-point_maze` into
`$DATASET_DIR/point_maze`.

## Dataset conversion

`ja data convert` converts a dataset in an older layout to the LeRobot v3.0
layout that the loaders read. It needs the `train` extra, plus `data-lewm` for
the cube source. Conversion re-encodes frames, so on a login node it refuses
and prints the `ja submit` command that runs it as a job.

```text
ja data convert {mp4,frames,ogbench-cube} --src SRC --out OUT [options]
```

The kind names the source layout. Every kind checks each decoded frame against
its source.

- `mp4` takes PushT-style episode videos and copies them without re-encoding.
- `frames` takes raw `.pth` frame tensors, as in point maze and two-room, and
  encodes them losslessly.
- `ogbench-cube` takes LeWM's OGBench cube HDF5 file.

| Option | Kinds | Meaning | Default |
| --- | --- | --- | --- |
| `--src SRC` | all | Source dataset directory, or the HDF5 file for `ogbench-cube`. Required. | none |
| `--out OUT` | all | Output dataset root. Required. | none |
| `--overwrite` | all | Replace `--out` if it exists. | off |
| `--license ID` | all | License recorded with the dataset, as an SPDX identifier. | none |
| `--source TEXT` | all | Provenance string recorded with the dataset. | the source path |
| `--chunk-cap-mb MB` | `mp4`, `ogbench-cube` | Size that joined video files pack up to, in MiB. | 195 |
| `--task TEXT` | `mp4`, `frames` | Task string written to `meta/tasks.parquet`. | empty |
| `--robot-type TEXT` | `mp4`, `frames` | Robot type in the dataset metadata. | `unknown` |
| `--subsets NAME ...` | `mp4` | Source subset folders to convert. | all |
| `--fps N` | `frames`, `ogbench-cube` | Output frame rate. | 10 |
| `--round-float` | `frames` | Round float frames to the nearest `uint8` level. Required for non-integer float frames. | off |
| `--split-ratio F` | `frames` | Train fraction when the source has no split. | 0.9 |
| `--split-seed N` | `frames`, `ogbench-cube` | Seed of the train/val split. | 42 |
| `--val-fraction F` | `ogbench-cube` | Fraction of episodes in `val/`. | 0.1 |
| `--n-episodes N` | `ogbench-cube` | Convert only the first `N` episodes. | all |
| `--workers N` | `ogbench-cube` | Parallel encoding workers. | 1 |

```bash
bin/ja data convert ogbench-cube \
  --src /data/cube_single_expert.h5 --out /data/cube-v3 --workers 8
```

This writes `train/` and `val/` datasets under `/data/cube-v3` and logs a JSON
summary. [Collection conversion and publishing](design/datasets.md) covers the
FFmpeg libraries the converter needs.

## Hub models

`ja model` exports a trained world model and publishes or fetches it as a Hub
model repo. [Exported weights](design/world-model.md#exported-weights)
describes the export format.

```text
ja model export <checkpoint> <out_dir>
ja model push <out_dir> --name NAME --license ID [--public] [--message MSG]
              [--results FILE] [--training-data REF]
ja model fetch <name>[@<revision>]
```

`export` reads a JEPA world-model training checkpoint, such as
`checkpoints/model_latest.pt`, and writes `model.safetensors` and `config.json`
into `<out_dir>`. Export rebuilds the model, so on a login node it refuses and
prints the command that runs it as a job:

```bash
bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>
```

A new training run can instead export at the end, with
`training.export_weights=true`.

`push` uploads an export with a generated model card to
`agentic-learning-ai-lab/jepa-agent-<name>` and prints the Hub commit. The repo
holds only the weights, the config and the card. `fetch` takes a name with an
optional revision, or an `hf://` model path. It downloads the repo into the
Hugging Face cache, checks the files against the hashes in `config.json` and
prints the local directory.

| Option | Meaning | Default |
| --- | --- | --- |
| `--name NAME` | `push`: model name, by convention `<env>-<encoder>-<arm>`. Required. | none |
| `--license ID` | `push`: Hub license id, such as `mit`. Required. | none |
| `--public` | `push`: create a public repo. Required to push to an existing public repo. | private |
| `--message MSG` | `push`: commit message on the Hub. | `<name>: upload` |
| `--results FILE` | `push`: a `ja bench table --format json` output to quote in the card. It must come from this model's weights. | none |
| `--training-data REF` | `push`: the Hub dataset the card names as training data, as `hf://<org>/<name>@<commit>`. | none |

## Benchmarks

`ja bench` runs a planning benchmark suite and turns its records into a table.
[Benchmarks](cluster.md#benchmarks) explains suite specs and what each run
records.

```text
ja bench run <spec> [--max-parallel N] [--bench-dir DIR] [--dry-run]
ja bench table <manifest> [--format md|csv|json] [--baseline FILE]
```

`run` checks the pinned files in a suite spec, submits one Slurm array with a
task per seed and prints the path of the run's `manifest.json`. `table` prints
one row with the mean ± sample SD of each metric, followed by the recorded,
missing and duplicate seeds.

| Option | Meaning | Default |
| --- | --- | --- |
| `--max-parallel N` | `run`: run at most `N` tasks at once. | no cap |
| `--bench-dir DIR` | `run`: root for the suite's run directories. | `$BENCH_DIR`, else `$SCRATCH/jepa-bench` |
| `--dry-run` | `run`: check the pins and write the run directory and manifest, then print the submission without making it. | off |
| `--format FMT` | `table`: output as `md`, `csv` or `json`. | `md` |
| `--baseline FILE` | `table`: an earlier `--format json` output with a `thresholds` entry. Adds per-metric deltas and regression flags. | none |

```bash
bin/ja bench run benchmarks/v0.1/pointmaze-cem.yaml
bin/ja bench table <bench_dir>/pointmaze-cem/<stamp>/manifest.json
```

A baseline's thresholds give each metric a tolerance:

```bash
bin/ja bench table <bench_dir>/pointmaze-cem/<old_stamp>/manifest.json --format json > baseline.json
# in baseline.json, fill the empty "thresholds" entry, for example
#   "thresholds": {"final_eval/success_rate": {"threshold": 0.05, "higher_is_better": true}}
bin/ja bench table <bench_dir>/pointmaze-cem/<stamp>/manifest.json --baseline baseline.json
# a metric is flagged when its mean is worse than the baseline's by more than its threshold
```

## Setup checks

`ja doctor` checks the checkout, the venv, the pinned image and the cluster
setup before you submit. It takes no options.

Each output line starts with `ok`, `note`, `warn` or `fail`, and the command
exits non-zero if any check fails. On a cluster it also checks that `env.sh` is
sourced, that the image file and the venv stamp are current, and that no path
is under `$HOME`. Off the cluster it skips those checks:

```text
note    no sbatch — off-cluster; skipping env.sh, tools, artifacts, image SIF, venv stamp and $HOME checks
ok      containers/IMAGE pins ghcr.io/agentic-learning-ai-lab/jepa-agent-base@sha256:6bb40d2945253b928b6f6628f41b452605ed2a14ad8fab1d9a41b54122799057
ok      .venv/bin/python present (the stamp is written by cluster prep jobs)
```
