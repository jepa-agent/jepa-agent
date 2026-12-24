# Command line

`bin/ja` is the command-line entry point to jepa-agent, and it works from any
directory. To call it as `ja`, link it into a directory on your PATH:

```bash
mkdir -p ~/.local/bin && ln -s "$(pwd)/bin/ja" ~/.local/bin/ja
```

All subcommands except `submit` and `doctor` run Python from the checkout's
`.venv`, which the first `ja submit` builds on a cluster. On your own machine,
run `uv sync`, and add `--extra train` for model export and dataset
conversion.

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
| [`ja bench expand`](#benchmarks) | Writes one suite spec per cell of a suite matrix | `ja bench expand projects/ja-benchmark-v0/suites` |
| [`ja bench run`](#benchmarks) | Runs a planning benchmark suite over its seeds | `ja bench run <spec>` |
| [`ja bench table`](#benchmarks) | Builds the results table of a finished run | `ja bench table <manifest>` |
| [`ja doctor`](#setup-checks) | Checks the checkout, venv, container image and cluster setup | `ja doctor` |

## Job submission

Run `ja submit` on the cluster login node after `source env.sh`.

```text
ja submit [submit options] [sbatch options] -- command [args...]
ja submit --commands FILE [submit options] [sbatch options]
```

Options that `submit` does not know go to `sbatch` unchanged, such as
`--gres=gpu:1` or `-t 4:00:00`, and relative paths resolve from the checkout.

| Option | Meaning | Default |
| --- | --- | --- |
| `--sweep` | Expand each comma list in `key=a,b` arguments into every combination, one array task each. `key=[a,b]` and quoted values such as `'b="x,y"'` stay single values. | off |
| `--commands FILE` | Run each line of `FILE` as one array task. Blank lines and `#` comments are skipped. | none |
| `--max-parallel N` | Run at most `N` array tasks at once. | no cap |
| `--dry-run` | Print the `sbatch` calls without submitting. | off |
| `--output PATH` | Slurm log path. Put `%`-patterns in the file name only. | `outputs/slurm/%x-%j.out`, or `%x-%A_%a.out` for an array |

When the venv or the image is missing or out of date, your job waits for a
short CPU prep job ([Job preparation](cluster.md#job-preparation)).

```bash
bin/ja submit --sweep --gres=gpu:1 -t 2:00:00 -- \
    python projects/adajepa/train.py seed=0,1,2 training.batch_size=32,64
```

## Hub datasets

Collection `<name>` is the Hub dataset repo `jepa-agent/<name>`, which holds a
`checksums.sha256` file. The benchmark's U-maze and Medium data are folders of
`jepa-agent/ja-benchmark`, not collections of their own: a config reads one
with `dataset.data_path=hf://jepa-agent/ja-benchmark/umaze`.

For datasets and models, a path such as `@feature/x` could name a branch or
a folder on a branch. Before a folder or file, omit the revision to use the
default branch, or specify a commit (7 to 40 hex digits) or a version tag
such as `v1` or `v1.2`. A repo without a subpath also accepts a branch or tag
name without a slash.

```text
ja data fetch <name> [<name> ...] [--dest DIR] [--revision REV] [--repo ID] [--allow-unverified]
ja data verify <dir>
ja data checksum <dir>
ja data push <dir> --name NAME --license ID [--public] [--repo ID] [--message MSG]
```

- `fetch` downloads each collection into `<dest>/<name>` and checks it against
  its checksums before it replaces an older copy.
- `verify` prints each problem it finds, then `ok` or a problem count, and
  exits non-zero on a problem.
- `checksum` writes `checksums.sha256` for a local collection.
- `push` writes the checksums, adds a short dataset card if the directory has
  none, and uploads the directory. Files in the Hub repo that are not in the
  directory are deleted.

| Option | Meaning | Default |
| --- | --- | --- |
| `--dest DIR` | `fetch`: directory that receives `<name>/`. | `$DATASET_DIR`, else `data/` |
| `--revision REV` | `fetch`: Hub tag or commit to download. | latest |
| `--repo ID` | `fetch`, `push`: repo id, when it is not `jepa-agent/<name>`. `fetch` takes it with one name only. | from the name |
| `--allow-unverified` | `fetch`: accept a repo that has no `checksums.sha256`. | off |
| `--name NAME` | `push`: collection name. Required. | none |
| `--license ID` | `push`: Hub license id, such as `cc-by-4.0`. Required. | none |
| `--public` | `push`: create a public repo. Required to push to an existing public repo. | private |
| `--message MSG` | `push`: commit message on the Hub. | `<name>: upload` |

```bash
# into $DATASET_DIR/pusht_noise, the folder dataset=pusht reads
bin/ja data fetch pusht_noise --repo jepa-agent/pusht_dinowm_noise
```

## Dataset conversion

`ja data convert` converts a dataset in an older layout to LeRobot v3.0. It
needs the `train` extra, plus `data-lewm` for the cube source. On a login node
it refuses and prints the `ja submit` command that runs it as a job.

```text
ja data convert {mp4,frames,ogbench-cube} --src SRC --out OUT [options]
```

Every kind checks each decoded frame against its source.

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

This writes `train/` and `val/` datasets under `/data/cube-v3`.
[Collection conversion and publishing](design/datasets.md) covers the FFmpeg
libraries the converter needs.

## Hub models

[Exported weights](design/world-model.md#exported-weights) describes the
export format.

```text
ja model export <checkpoint> <out_dir>
ja model push <out_dir> --name NAME --license ID [--public] [--repo ID] [--message MSG]
              [--results FILE] [--training-data REF]
ja model fetch <name>[@<revision>]
ja model fetch hf://<org>/<repo>[@<revision>][/<folder>]
```

`export` reads a JEPA world-model training checkpoint, such as
`checkpoints/model_latest.pt`, and writes `model.safetensors` and `config.json`
into `<out_dir>`. On a login node it refuses and prints the command that runs
it as a job:

```bash
bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>
```

A new training run can instead export at the end, with
`training.export_weights=true`.

`push` uploads an export with a generated model card to `jepa-agent/<name>`
and prints the Hub commit. `fetch` downloads the export into the Hugging Face
cache, checks the files against the hashes in its `config.json` and prints
the local directory. To fetch only the UMaze stop-grad model from the
model zoo, run the following command.

```bash
bin/ja model fetch hf://jepa-agent/model-zoo@46af7f6/umaze/sg/ja-v0
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--name NAME` | `push`: model name, by convention `<env>-<encoder>-<arm>`. Required. | none |
| `--license ID` | `push`: Hub license id, such as `mit`. Required. | none |
| `--public` | `push`: create a public repo. Required to push to an existing public repo. | private |
| `--message MSG` | `push`: commit message on the Hub. | `<name>: upload` |
| `--results FILE` | `push`: a `ja bench table --format json` output to quote in the card. It must come from this model's weights. | none |
| `--training-data REF` | `push`: the Hub dataset the card names as training data, as `hf://<org>/<name>@<commit>`. | none |

## Benchmarks

[Benchmarks](cluster.md#benchmarks) explains suite specs and what each run
records.

```text
ja bench expand <matrix> [--out DIR] [--bench-dir DIR]
ja bench run <spec> [--max-parallel N] [--bench-dir DIR] [--dry-run]
ja bench table <manifest> [--format md|csv|json] [--baseline FILE]
```

`expand` writes the suite specs of a matrix, a YAML file or a folder such as
`projects/ja-benchmark-v0/suites`, and prints their paths. `run` checks the pinned files in a suite spec, submits one Slurm array with a
task per seed and prints the path of the run's `manifest.json`. `table` prints
one row with the mean ± sample SD of each metric, followed by the recorded,
missing and duplicate seeds.

| Option | Meaning | Default |
| --- | --- | --- |
| `--out DIR` | `expand`: where the specs go. | `<bench root>/specs/<matrix name>` |
| `--max-parallel N` | `run`: run at most `N` tasks at once. | no cap |
| `--bench-dir DIR` | `run` and `expand`: root for the suite's run directories and generated specs. | `$BENCH_DIR`, else `$SCRATCH/jepa-bench` |
| `--dry-run` | `run`: check the pins and write the run directory and manifest, then print the submission without making it. | off |
| `--format FMT` | `table`: output as `md`, `csv` or `json`. | `md` |
| `--baseline FILE` | `table`: an earlier `--format json` output with a `thresholds` entry. Adds per-metric deltas and regression flags. | none |

```bash
bin/ja bench expand projects/ja-benchmark-v0/suites
bin/ja bench run <bench_dir>/specs/v0/v0-umaze-hard-svreg-cem.yaml
bin/ja bench table <bench_dir>/v0-umaze-hard-svreg-cem/<stamp>/manifest.json
```

A baseline's thresholds give each metric a tolerance:

```bash
bin/ja bench table <bench_dir>/v0-umaze-hard-svreg-cem/<old_stamp>/manifest.json --format json > baseline.json
# in baseline.json, fill the empty "thresholds" entry, for example
#   "thresholds": {"final_eval/success_rate": {"threshold": 0.05, "higher_is_better": true}}
bin/ja bench table <bench_dir>/v0-umaze-hard-svreg-cem/<stamp>/manifest.json --baseline baseline.json
# a metric is flagged when its mean is worse than the baseline's by more than its threshold
```

## Setup checks

`ja doctor` takes no options and checks the checkout, the venv, the pinned
image and the cluster setup before you submit. Each output line starts with
`ok`, `note`, `warn` or `fail`, and the command exits non-zero if any check
fails. Off the cluster it skips the cluster checks:

```text
note    no sbatch — off-cluster; skipping env.sh, tools, artifacts, image SIF, venv stamp and $HOME checks
ok      containers/IMAGE pins ghcr.io/agentic-learning-ai-lab/jepa-agent-base@sha256:6bb40d2945253b928b6f6628f41b452605ed2a14ad8fab1d9a41b54122799057
ok      .venv/bin/python present (the stamp is written by cluster prep jobs)
```
