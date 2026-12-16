# Running on a cluster

This page shows how to run jepa-agent jobs on a Slurm cluster. Each job runs
the checkout's `.venv` inside the lab's container image. You never build the
venv or pull the image yourself; `ja submit`'s prep job does both.

## Requirements

The cluster needs Slurm and Apptainer, but the host needs neither Python nor
uv. The login node needs Bash, `realpath` and `sha256sum`, and the compute
nodes need `flock`.

## One-time setup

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
- `SIF_DIR`: the directory of container images. On the NYU cluster, ask in
  the lab channel for the lab's shared one.
- `DATASET_DIR`: the dataset root, one LeRobot v3.0 collection per dataset
  name. On the NYU cluster, ask in the lab channel for the path of the lab's
  converted copy. Elsewhere, download collections into it with `bin/ja data fetch <name>`
  after the first `submit` has built the venv.

If you run benchmarks, also set `JEPA_ARTIFACTS` to the lab's shared artifacts
directory. The template's other storage paths already point at
`/scratch/$USER`.

## Job submission

Run `source env.sh` in each new shell. `bin/ja submit` takes Slurm options
before `--` and the command after it, and
[Command line](cli.md#job-submission) lists the options of `submit` itself.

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

`python` and other console scripts come from the checkout's `.venv`, and
relative paths resolve from the checkout. Logs go to `outputs/slurm/%x-%j.out`, or `%x-%A_%a.out` for an
array, unless you pass `--output`. Prep jobs log to
`outputs/slurm/prep-%j.out`.

A sweep or a command file runs as one Slurm array, so use one instead of
calling `sbatch` in a loop. Arrays have no concurrency cap, so pass
`--max-parallel N` only when an array would crowd a shared quota. In a sweep,
`key=[a,b]` and quoted values such as `'b="x,y"'` are single values.

## Setup checks, data and models

Run `bin/ja doctor` before your first submission to check `env.sh`, the image,
the venv and `$HOME` paths. [Command line](cli.md) documents the `ja`
subcommands for datasets and models. On a login node, dataset conversion and
model export refuse and print the `bin/ja submit` command that runs them as a
job.

## Benchmarks

A benchmark suite runs one planning evaluation over several seeds, so that two
checkpoints can be compared on exactly the same tasks. A suite spec pins every
input.

```yaml
# one of the specs that `ja bench expand projects/ja-benchmark-v0.5/suites` writes
suite: v0.5-umaze-hard-svreg-cem
entry: projects/ja-benchmark-v0.5/plan.py
config: plan_mpc
overrides: [env=point_maze, dataset=point_maze, objective=all, planner=cem]
dataset:
  data_path: hf://agentic-learning-ai-lab/jepa-agent-point_maze
  revision: e3b9d6038b1d3d5fff272c76a2ef9b1afedc7e29
tasks:
  file: hf://jepa-agent/ja-benchmark@<commit>/umaze/leveled_eval/hard/seeds/task_spec_s{seed}.npz
  sha256: {100: "<digest>", 101: "<digest>", 102: "<digest>"}
checkpoint:
  path: hf://jepa-agent/ja-benchmark-v0.5@<commit>/umaze/svreg
  sha256: "<digest>"
eval_seeds: [100, 101, 102]
sbatch: [--gres=gpu:1, --time=4:00:00]
```

### Suite specs

The task file and the checkpoint are checked against their sha256 digests at
submit time and again when each task starts. An `hf://` dataset revision is
resolved to its commit at submit time, so every seed reads the same data. A
local data path is not verified. An `hf://` checkpoint names a model repo, or a
folder of one after the commit (`hf://<org>/<name>@<commit>/<folder>`) when the
repo holds several models.

Paths in a spec may name environment variables as `${NAME}`, which keeps
personal directories out of committed specs. The spec must live in the
checkout or under the bench root.

The task file is a local path or a file in a Hub dataset, written
`hf://<org>/<name>@<commit>/<path>`. When each seed has its own tasks, the path
names `{seed}` and `sha256` maps every evaluation seed to its file's digest.

### Suite matrices

A benchmark with many suites is one matrix. `ja bench expand` writes a spec
for every combination of environment, task set, model and planner, named
`<name>-<env>-<tasks>-<model>-<planner>`.

```yaml
# a matrix in one file
name: v0.5
entry: projects/ja-benchmark-v0.5/plan.py
config: plan_mpc
overrides: []                        # for every suite
eval_seeds: [100, 101, 102]
sbatch: [--gres=gpu:1, --time=4:00:00]
planners:
  gd: [planner=gd]                   # overrides this planner adds
  cem: [planner=cem]
envs:
  umaze:
    overrides: [env=point_maze, dataset=point_maze, objective=all]
    dataset: {data_path: hf://..., revision: <commit>}
    tasks:
      hard: {file: hf://.../task_spec_s{seed}.npz, sha256: {100: ..., 101: ..., 102: ...}}
    models:
      svreg: {path: hf://jepa-agent/ja-benchmark-v0.5@<commit>/umaze/svreg, sha256: ...}
```

A matrix can also be a folder, as `projects/ja-benchmark-v0.5/suites` is.
`common.yaml` holds everything but `envs`, and every other `*.yaml` file maps
environment names to their cells:

```text
suites/
  common.yaml       # name, entry, config, overrides, eval_seeds, sbatch, planners
  umaze.yaml        # umaze: {overrides, dataset, tasks, models}
  egoumaze.yaml     # egoumaze-1traj: {...}, egoumaze-4traj: {...}, ...
```

```bash
bin/ja bench expand projects/ja-benchmark-v0.5/suites     # writes $BENCH_DIR/specs/v0.5/*.yaml, prints the paths
```

The generated specs are not committed. [Benchmark v0.5](../projects/ja-benchmark-v0.5/README.md)
describes its environments, methods and protocol.

### Suite runs

`ja bench run` submits one Slurm array with a task per seed:

```bash
bin/ja bench run "$BENCH_DIR/specs/v0.5/v0.5-umaze-hard-svreg-cem.yaml"
```

Each run lands under `${BENCH_DIR:-$SCRATCH/jepa-bench}/<suite>/<stamp>/`,
with a `manifest.json` that lists the pinned inputs and the job ids.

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

Each task writes a `record.json` with its `final_eval/*` metrics, resolved
config and provenance: input digests, `uv.lock`, container image, commit, and
start and end times. A field that cannot be determined is recorded as
unavailable.

### Result tables

`ja bench table <manifest>` prints the mean ± sample SD of each metric over the
seeds that recorded it. Missing and duplicate runs, non-finite values and seeds
that lack a metric are listed, not averaged. To compare with an earlier result,
pass `--baseline` ([format](cli.md#benchmarks)) to add deltas and regression
flags.

### Spread over seeds

Eval seeds don't resample tasks, so the spread over seeds measures the
planner, not the task draw.

- GD and MPC start from zeros with no action noise, so their spread comes only
  from GPU nondeterminism and is often exactly 0.
- CEM samples its candidates, so its spread is the planner's own.

## Job preparation

Before your job runs, `submit` makes sure the venv and the image are current:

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
checkout waits until they finish. To change dependencies while jobs run, use a
second checkout.

`JEPA_SYNC_ARGS` defaults to `--all-extras --no-extra envs-isaaclab`, because
the `envs-metaworld` and `envs-isaaclab` extras pin different MuJoCo versions
and a checkout can install only one of them.

## Container image

Jobs run in `ghcr.io/agentic-learning-ai-lab/jepa-agent-base`, which holds only
the OS layer: CUDA and cuDNN, FFmpeg 7, the EGL and GL front ends, OSMesa,
jemalloc and uv. `containers/IMAGE` pins its digest, and the next `submit`
after a change to that line pulls the new image. To use a specific image file
instead, set `SIF` in `env.sh`.

| Variant | Use when |
| --- | --- |
| `cuda13.0` (pinned) | the node driver supports CUDA 13 (R580+), which the locked torch build needs |
| `cuda12.8` | older R570 nodes; torch must then come from a CUDA 12 index as well |

GPU rendering needs `MUJOCO_GL=egl`, which the template sets.
`containers/README.md` explains how the image is built and how to pull it for
Docker.

## Storage outside $HOME

Cluster home directories are small, 50 GB and 30k files at NYU, and a full home
breaks logins. Keep the checkout on scratch, where `env.sh` also points each
tool's storage:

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

On the NYU cluster, scratch deletes files unused for 60 days, so keep anything
that must last in the project space or on the Hub.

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
`host_run_array.sbatch` run a host `.venv` directly, without `submit`. You
provide Python, FFmpeg and GL yourself, as the scripts' headers describe.
