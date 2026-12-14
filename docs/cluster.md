# Running on a cluster

This page is for anyone who runs jepa-agent jobs on a Slurm cluster. It covers
setup, job submission, benchmarks, storage and troubleshooting. Each job runs
the checkout's `.venv` inside the lab's container image, and you submit it with
one command, `ja submit`. You never build the venv or pull the image yourself,
because `submit` prepares either one in a short CPU job before yours starts
when it is missing or out of date.

## Requirements

The cluster needs Slurm and Apptainer, and you don't need Python or uv on the
host. The login node needs Bash, `realpath` and `sha256sum`, and the compute
nodes need `flock`.

## One-time setup

Clone the repository on scratch and create your `env.sh` from the template:

```bash
cd /scratch/$USER
git clone https://github.com/agentic-learning-ai-lab/jepa-agent.git
cd jepa-agent
cp scripts/slurm/env.example.sh env.sh && chmod 600 env.sh   # git-ignored; may hold keys
$EDITOR env.sh
```

In `env.sh`, set at least these variables:

- `SBATCH_ACCOUNT`: your Slurm account, if the cluster requires one.
- `SBATCH_PARTITION`: your GPU partition.
- `JEPA_PREP_SBATCH_ARGS`: the CPU partition for prep jobs, for example
  `--partition=cpu_short`.
- `SIF_DIR`: the directory that holds images, which a lab can share. On the NYU
  cluster, use the lab's directory and ask in the lab channel for its path.
- `DATASET_DIR`: the dataset root that the configs read, holding one LeRobot
  v3.0 collection per dataset name. `bin/ja data fetch <name>` downloads a
  published collection into it once the first `submit` has built the venv.
  On the NYU cluster, the lab keeps a converted copy of its collections; ask
  in the lab channel for its path and point `DATASET_DIR` there. Data in an
  older layout fails with "not a LeRobot v3.0 dataset" until
  `bin/ja data convert` has converted it.

The other storage paths in the template already point at `/scratch/$USER`.

## Job submission

Run `source env.sh` in each new shell, then submit with `bin/ja submit`. The
script finds the checkout itself, so you can call it from any directory, and the
examples below use `bin/ja`. To put a bare `ja` on your PATH, link it into
`~/.local/bin`, which must exist and be on PATH:

```bash
mkdir -p ~/.local/bin && ln -s "$(pwd)/bin/ja" ~/.local/bin/ja
```

You can also call `scripts/slurm/submit` directly. In both forms, Slurm options
go before `--` and the command goes after it. [Command line](cli.md#job-submission)
lists the options that belong to `submit` itself.

```bash
# one job
bin/ja submit --gres=gpu:1 -t 4:00:00 -- \
    python projects/adajepa/train.py

# a sweep: comma lists expand into every combination, one array task each
bin/ja submit --sweep --gres=gpu:1 -t 2:00:00 -- \
    python projects/adajepa/train.py seed=0,1,2 training.batch_size=32,64

# commands from a file, one per line
bin/ja submit --commands commands.txt --gres=gpu:1

# print the sbatch calls without submitting
bin/ja submit --dry-run -- python projects/adajepa/train.py
```

### Commands and paths

`python`, `pytest` and other console scripts come from the checkout's `.venv`.
Relative command and data paths resolve from the checkout, not from the
directory where you called `bin/ja`.

Logs go to `outputs/slurm/%x-%j.out`, or `outputs/slurm/%x-%A_%a.out` for an
array, unless you pass `--output`. Prep jobs always log to
`outputs/slurm/prep-%j.out`.

### Sweeps and command files

A sweep or a command file runs as one Slurm array. Use one of them instead of
calling `sbatch` in a loop. The array has no concurrency cap by default, because
Slurm's per-user QOS already limits how many of your jobs run at once. Pass
`--max-parallel N` when the array would crowd a shared quota, for example many
GPU tasks while other jobs of yours need the same QOS.

In a sweep, `key=[a,b]` and quoted values such as `'b="x,y"'` are single values,
not lists to expand.

## Setup checks, data and models

Other `ja` subcommands check your setup and move data and models.
[Command line](cli.md) lists the options of each one.

- `bin/ja doctor` checks `env.sh`, the image, the venv and `$HOME` paths before
  you submit.
- `bin/ja data fetch <name>` downloads a published collection into
  `$DATASET_DIR`, and `python -m jepa_agent.hub fetch <name>` does the same
  from any install.
- `bin/ja data convert` turns a dataset in an older layout into the LeRobot
  v3.0 collection the loaders read, as a job.
- `bin/ja model push <export_dir> --name <name> --license <hub-license-id>`
  publishes an exported model, and `bin/ja model fetch <name>` fetches one.
  `docs/design/world-model.md` describes the export format.

`bin/ja model export <checkpoint> <out_dir>` rebuilds the model, which is
compute, so on a cluster it runs in a job:

```bash
bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>
```

On a login node, `ja model export` refuses and prints that command. A new run
can instead export at the end of training with `training.export_weights`.

## Benchmarks

A benchmark suite runs one planning evaluation over several seeds so that two
checkpoints can be compared on exactly the same tasks. A suite spec,
such as `benchmarks/v0.1/pointmaze-cem.yaml`, pins the planning entry point and
config, the dataset revision, the task file, the checkpoint and the eval seeds.
Each run then records enough to tell later what it ran on.

### Suite specs

The task file and the checkpoint are checked against the sha256 in the spec
before anything is submitted, and again when each task starts. At submit time,
the revision of an `hf://` dataset is resolved to its fixed commit, so every
seed reads the same data even if the revision moves later. A local data path
is used as it is, without verification.

The data, task and checkpoint paths may name environment variables in the form
`${NAME}`, which keeps a committed spec free of personal directories. `env.sh`
sets these variables, and `JEPA_ARTIFACTS` points at the lab's shared, read-only
benchmark artifacts. The spec must live in the checkout or under the bench root.

### Suite runs

To run a suite, pass its spec to `ja bench run`:

```bash
bin/ja bench run benchmarks/v0.1/pointmaze-cem.yaml
```

The command submits one Slurm array with a task per seed, and `--max-parallel N`
caps how many run at once. Each run lands under
`${BENCH_DIR:-$SCRATCH/jepa-bench}/<suite>/<stamp>/`, next to a `manifest.json`
that lists the pinned inputs and the job ids. Each task writes a `record.json`
with its `final_eval/*` metrics, its resolved config and its provenance, such as
the input digests, `uv.lock`, the container image, the commit and the start and
end times. A field that cannot be determined is recorded as unavailable, never
guessed.

`BENCH_DIR` defaults to `/scratch/$USER/jepa-bench` in the template. Like the
other storage paths, it must not be under `$HOME`, and it is bound into the
container wherever the runs land.

### Result tables

`ja bench table <manifest>` prints the mean ± sample SD of each metric over the
seeds that recorded it. Missing and duplicate runs, non-finite values and the
seeds that lack a given metric are listed rather than averaged. To compare with
an earlier result, pass `--baseline` with a previous `--format json` output and
per-metric thresholds, for example
`{"final_eval/success_rate": {"threshold": 0.05, "higher_is_better": true}}`.
The table then adds deltas and regression flags.

### Spread over seeds

A suite's spread over seeds measures the planner, not task sampling, because a
suite evaluates one pinned task set and its eval seeds don't resample tasks.
Two checkpoints compared on the same suite therefore differ by the model, not
by which tasks were drawn.

- GD and MPC start from zeros with no action noise, so their spread over seeds
  comes only from GPU nondeterminism and is often exactly 0.
- CEM samples its candidates, so its spread is the planner's own.

## Job preparation

Before your job runs, `submit` prepares the venv and the image in three steps:

1. On the login node, it compares a hash of `uv.lock`, `pyproject.toml`,
   `.python-version` and `JEPA_SYNC_ARGS` with the stamp in `.venv/`. It also
   looks for the image pinned in `containers/IMAGE` under `SIF_DIR`.
2. If either is stale, a CPU prep job pulls the image and syncs the venv with
   `uv sync --frozen` inside the image, and your job waits for the prep job to
   succeed. A pull took 140 s on Torch.
3. Your job checks the stamp again and runs your command in the image. It uses
   `--nv` when the job has GPUs, and binds in the storage paths from `env.sh`.

A running job holds a shared lock on the venv, so a prep job for the same
checkout waits until those jobs finish. If you need to change dependencies
while jobs run, use a second checkout.

`JEPA_SYNC_ARGS` defaults to `--all-extras --no-extra envs-isaaclab`, because the
`envs-metaworld` and `envs-isaaclab` extras pin different MuJoCo versions and a
checkout can use only one of them.

## Container image

`ghcr.io/agentic-learning-ai-lab/jepa-agent-base` holds only the OS layer, which
is CUDA and cuDNN, FFmpeg 7, the EGL and GL front ends, OSMesa, jemalloc and uv.
Python dependencies live in `.venv`, and system libraries and bundled tools live
in the image. `containers/IMAGE` pins the image digest, so an image update is a
PR that changes that line, and the next `submit` pulls the new image. To use a
specific image file instead, set `SIF` in `env.sh`.

| Variant | Use when |
| --- | --- |
| `cuda13.0` (pinned) | the node driver supports CUDA 13 (R580+), which the locked torch build needs |
| `cuda12.8` | older R570 nodes; torch must then come from a CUDA 12 index as well |

GPU rendering needs `MUJOCO_GL=egl`, which the template sets, and the image
carries the GL libraries that EGL rendering needs under Apptainer `--nv`.

`containers/README.md` explains how the image is built and how to pull it for
Docker.

## Storage outside $HOME

Cluster home directories are small, 50 GB and 30k files at NYU, and a full home
breaks logins. The checkout, venv, images, logs, caches and the container's home
all live on scratch, and `env.sh` sets one storage variable per tool:

| Variable | Holds |
| --- | --- |
| `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` | uv's packages and interpreters |
| `HF_HOME` | Hub downloads and `hf://` data |
| `TORCH_HOME` | torch.hub weights (DINOv2) |
| `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH` | compiled kernels |
| `XDG_CACHE_HOME`, `MPLCONFIGDIR` | other caches, matplotlib |
| `APPTAINER_CACHEDIR`, `APPTAINER_CONFIGDIR` | pulled layers, Apptainer settings |
| `APPTAINER_HOME` | the container's home (`--home`) |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_CONFIG_DIR`, `WANDB_DATA_DIR` | W&B runs, artifacts, settings |
| `BENCH_DIR` | `ja bench` runs and records |

`submit` refuses a checkout or any of these paths under `$HOME`.

Keep credentials in `env.sh` as `WANDB_API_KEY` and `HF_TOKEN`, and don't run
`wandb login` or `hf auth login`, because both write under `$HOME`.

Leave `APPTAINER_TMPDIR` unset and keep `TMPDIR` off scratch, because unpacking
an image on NFSv4 scratch fails.

On the NYU cluster, scratch deletes files that have not been used for 60 days.
Caches refill on their own, but anything that must last belongs in the project
space or on the Hub.

## Troubleshooting

| Message or symptom | Check |
| --- | --- |
| `source env.sh: set <NAME> on scratch` | `env.sh` not sourced in this shell, or a variable missing |
| `path under $HOME: ...` | the checkout or a path in `env.sh` is under `$HOME` |
| `venv stamp changed or missing; resubmit` | `uv.lock`, `pyproject.toml`, `.python-version` or `JEPA_SYNC_ARGS` changed after submitting; submit again |
| `put %-patterns in the file name` | `--output` has a `%` pattern in its directory |
| dataloader memory grows until the job is killed | `APPTAINERENV_LD_PRELOAD` (jemalloc) removed from `env.sh` |
| GL context errors from mujoco | `MUJOCO_GL` not `egl` on a GPU node (use `osmesa` only on CPU nodes) |
| ManiSkill planning dies with `vk::DeviceLostError` at the first frame | SAPIEN's Vulkan rendering fails on some H200 nodes; run rendering jobs on L40S or RTX 6000 nodes. Training uses CUDA only and runs anywhere |

## Runs without a container

For sites without Apptainer, `scripts/slurm/host_run.sbatch` and
`host_run_array.sbatch` run a host `.venv` without the container. You then
provide Python, FFmpeg and GL yourself, as the scripts' headers describe, and
`submit` does not use these scripts.
