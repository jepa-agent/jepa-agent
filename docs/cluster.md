# Running on a cluster

This page shows how to run jepa-agent jobs on a Slurm cluster: setup, job
submission, benchmarks, storage and troubleshooting. Each job runs the
checkout's `.venv` inside the lab's container image, and `bin/ja submit`
builds the venv and pulls the image in a short CPU job when either is missing
or out of date.

## Requirements

The cluster needs Slurm and Apptainer, but the host needs neither Python nor
uv. The login node needs Bash, `realpath` and `sha256sum`, and the compute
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
- `SIF_DIR`: the directory that holds container images, which a lab can share.
  On the NYU cluster, ask in the lab channel for the lab's directory.
- `DATASET_DIR`: the dataset root, with one LeRobot v3.0 collection per
  dataset name. On the NYU cluster, point it at the lab's converted copy and
  ask in the lab channel for its path. Elsewhere, download collections into it
  with `bin/ja data fetch <name>` after the first `submit` has built the venv.

If you run benchmarks, also set `JEPA_ARTIFACTS` to the lab's shared artifacts
directory. The template's other storage paths already point at
`/scratch/$USER`.

## Job submission

Run `source env.sh` in each new shell, then submit with `bin/ja submit`, with
Slurm options before `--` and the command after it.
[Command line](cli.md#job-submission) lists the options of `submit` itself and
shows how to call it as `ja`.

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

`python`, `pytest` and other console scripts come from the checkout's `.venv`,
and relative paths resolve from the checkout, not from the directory where you
ran `bin/ja`. Logs go to `outputs/slurm/%x-%j.out`, or
`outputs/slurm/%x-%A_%a.out` for an array, unless you pass `--output`. Prep jobs
always log to `outputs/slurm/prep-%j.out`.

### Sweeps and command files

A sweep or a command file runs as one Slurm array, so use one instead of
calling `sbatch` in a loop. Arrays have no concurrency cap by default, because
Slurm's per-user QOS already limits how many of your jobs run at once. Pass
`--max-parallel N` only when an array would crowd a shared quota. In a sweep,
`key=[a,b]` and quoted values such as `'b="x,y"'` are single values, not lists
to expand.

## Setup checks, data and models

Run `bin/ja doctor` before your first submission to check `env.sh`, the image,
the venv and `$HOME` paths. Other `ja` subcommands fetch, convert and publish
datasets and models, and [Command line](cli.md) documents each one. Dataset
conversion and model export are compute, so on a login node they refuse and
print the `bin/ja submit` command that runs them as a job.

## Benchmarks

A benchmark suite runs one planning evaluation over several seeds, so that two
checkpoints can be compared on exactly the same tasks. A suite spec, such as
`benchmarks/v0.1/pointmaze-cem.yaml`, pins the planning entry point and config,
the dataset revision, the task file, the checkpoint and the eval seeds.

```yaml
# benchmarks/v0.1/pointmaze-cem.yaml, without its comments
suite: pointmaze-cem
entry: projects/temporal-straightening/plan.py
config: plan_cem
overrides: [env=point_maze, dataset=point_maze, +dataset.stats_from=train_val, n_evals=50]
dataset:
  data_path: hf://agentic-learning-ai-lab/jepa-agent-point_maze
  revision: e3b9d6038b1d3d5fff272c76a2ef9b1afedc7e29
tasks:
  file: ${JEPA_ARTIFACTS}/benchmarks/v0.1/pointmaze-umaze/task_spec.npz
  sha256: "658d47f4e74c56e0113c0d731709d620d9f1cc0394da4a17fdaa9178ee9a78cd"
checkpoint:
  path: hf://agentic-learning-ai-lab/jepa-agent-pointmaze-umaze-dino_channel-base@ac1e314fbd472f7fc4848a71a45949c35992d530
  sha256: "ecd3c61f64d86c6d642a23531d983108c2768c61208a831968aca7e9cc907762"
eval_seeds: [100, 101, 102]
sbatch: [--gres=gpu:1, "-t", "4:00:00"]
```

### Suite specs

The task file and the checkpoint are checked against the sha256 digests in the
spec before anything is submitted, and again when each task starts. An `hf://`
dataset revision is resolved to its commit at submit time, so every seed reads
the same data. A local data path is used as it is, without verification.

Paths in a spec may name environment variables as `${NAME}`, which keeps
personal directories out of committed specs. `env.sh` sets these variables,
and `JEPA_ARTIFACTS` points at the lab's shared, read-only benchmark artifacts.
The spec must live in the checkout or under the bench root.

### Suite runs

To run a suite, pass its spec to `ja bench run`:

```bash
bin/ja bench run benchmarks/v0.1/pointmaze-cem.yaml
```

The command submits one Slurm array with a task per seed. Each run lands under
`${BENCH_DIR:-$SCRATCH/jepa-bench}/<suite>/<stamp>/`, with a `manifest.json`
that lists the pinned inputs and the job ids.

```text
# sketch of one task's command, as task_command in jepa_agent/bench.py builds it
# <run_dir> is <suite>/<stamp>/seed<seed> under the bench root
python -m jepa_agent.bench begin --run <run_dir> &&     # re-check the digests, stamp provenance
python <entry> --config-name=<config> <overrides> ckpt_path=<checkpoint.path> \
    task_source=file task_spec_path=<tasks.file> dataset.data_path=<data_path> \
    seed=<seed> hydra.run.dir=<run_dir> &&
python -m jepa_agent.bench end --run <run_dir> &&       # stamp the end time and dataset commit
python -m jepa_agent.bench record --run <run_dir>       # write <run_dir>/record.json
```

Each task writes a `record.json`
with its `final_eval/*` metrics, its resolved config and its provenance: the
input digests, `uv.lock`, the container image, the commit, and the start and
end times. A field that cannot be determined is recorded as unavailable, never
guessed.

### Result tables

`ja bench table <manifest>` prints the mean ± sample SD of each metric over the
seeds that recorded it. Missing and duplicate runs, non-finite values and seeds
that lack a metric are listed, not averaged. To compare with an earlier result,
pass `--baseline` with per-metric thresholds ([format](cli.md#benchmarks)), and
the table adds deltas and regression flags.

### Spread over seeds

A suite evaluates one pinned task set, and its eval seeds don't resample
tasks. The spread over seeds therefore measures the planner, and two
checkpoints on the same suite differ by the model, not by the tasks drawn.

- GD and MPC start from zeros with no action noise, so their spread comes only
  from GPU nondeterminism and is often exactly 0.
- CEM samples its candidates, so its spread is the planner's own.

## Job preparation

Before your job runs, `submit` makes sure the venv and the image are current:

1. On the login node, it hashes `uv.lock`, `pyproject.toml`, `.python-version`
   and `JEPA_SYNC_ARGS` and compares the hash with the stamp in `.venv/`. It
   also looks for the image pinned in `containers/IMAGE` under `SIF_DIR`.
2. If either is stale, a CPU prep job pulls the image and runs
   `uv sync --frozen` inside it, and your job waits for the prep job to
   succeed.
3. Your job checks the stamp again and runs your command in the image, with
   `--nv` when it has GPUs and with the storage paths from `env.sh` bound in.

```text
# sketch of scripts/slurm/submit, prep.sbatch and run.sbatch
stamp = sha256(uv.lock, pyproject.toml, .python-version, JEPA_SYNC_ARGS)
sif = $SIF or $SIF_DIR/<image>@sha256-<digest>.sif       # the image containers/IMAGE pins
if sif is missing or .venv/.jepa-sync-stamp != stamp:
    prep = sbatch $JEPA_PREP_SBATCH_ARGS prep.sbatch       # CPU job, 30 minutes
    add --dependency=afterok:<prep> to your sbatch options
sbatch <your options> run.sbatch <command>                 # run_array.sbatch for an array
# prep.sbatch: pull the image if missing; under an exclusive venv lock, if the venv's stamp
#   differs, uv sync --frozen $JEPA_SYNC_ARGS in the image and write the stamp
# run.sbatch: under a shared venv lock, check the stamp, then apptainer exec [--nv] sif <command>
```

Running jobs hold a shared lock on the venv, so a prep job for the same
checkout waits until they finish. If you need to change dependencies while
jobs run, use a second checkout.

`JEPA_SYNC_ARGS` defaults to `--all-extras --no-extra envs-isaaclab`, because
the `envs-metaworld` and `envs-isaaclab` extras pin different MuJoCo versions
and a checkout can install only one of them.

## Container image

Jobs run in `ghcr.io/agentic-learning-ai-lab/jepa-agent-base`, which holds only
the OS layer: CUDA and cuDNN, FFmpeg 7, the EGL and GL front ends, OSMesa,
jemalloc and uv. Python dependencies live in `.venv`, not in the image.
`containers/IMAGE` pins the image digest, so an image update is a PR that
changes that line, and the next `submit` pulls the new image. To use a specific
image file instead, set `SIF` in `env.sh`.

| Variant | Use when |
| --- | --- |
| `cuda13.0` (pinned) | the node driver supports CUDA 13 (R580+), which the locked torch build needs |
| `cuda12.8` | older R570 nodes; torch must then come from a CUDA 12 index as well |

GPU rendering needs `MUJOCO_GL=egl`, which the template sets.
`containers/README.md` explains how the image is built and how to pull it for
Docker.

## Storage outside $HOME

Cluster home directories are small, 50 GB and 30k files at NYU, and a full home
breaks logins. Keep the checkout, venv, images, logs, caches and the
container's home on scratch, where `env.sh` points one storage variable per
tool:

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

`submit` refuses to run when the checkout or any of these paths is under
`$HOME`.

Keep credentials in `env.sh` as `WANDB_API_KEY` and `HF_TOKEN`, and don't run
`wandb login` or `hf auth login`, because both write under `$HOME`. Leave
`APPTAINER_TMPDIR` unset and keep `TMPDIR` off scratch, because unpacking an
image on NFSv4 scratch fails.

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
| `not a LeRobot v3.0 dataset` | the data is in an older layout; convert it with `bin/ja data convert` |
| dataloader memory grows until the job is killed | `APPTAINERENV_LD_PRELOAD` (jemalloc) removed from `env.sh` |
| GL context errors from mujoco | `MUJOCO_GL` not `egl` on a GPU node (use `osmesa` only on CPU nodes) |
| ManiSkill planning dies with `vk::DeviceLostError` at the first frame | SAPIEN's Vulkan rendering fails on some H200 nodes; run rendering jobs on L40S or RTX 6000 nodes. Training uses CUDA only and runs anywhere |

## Runs without a container

On a cluster without Apptainer, `scripts/slurm/host_run.sbatch` and
`host_run_array.sbatch` run a host `.venv` directly. You then provide Python,
FFmpeg and GL yourself, as the scripts' headers describe, and `submit` does not
use these scripts.
