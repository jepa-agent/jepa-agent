# Running on a cluster

Jobs run the checkout's `.venv` inside the lab's container image, submitted with
one command, `ja submit`. You never build the venv or pull the image
yourself: when either is missing or out of date, `submit` does it in a short CPU
job before yours starts.

Requirements: a Slurm cluster with Apptainer; Bash, `realpath` and `sha256sum`
on the login node; `flock` on compute nodes. No Python or uv on the host.

## Setup, once

```bash
cd /scratch/$USER
git clone https://github.com/agentic-learning-ai-lab/jepa-agent.git
cd jepa-agent
cp scripts/slurm/env.example.sh env.sh && chmod 600 env.sh   # git-ignored; may hold keys
$EDITOR env.sh
```

In `env.sh`, set at least:

- `SBATCH_ACCOUNT`: your Slurm account, if the cluster requires one.
- `SBATCH_PARTITION`: your GPU partition.
- `JEPA_PREP_SBATCH_ARGS`: the CPU partition for prep jobs, e.g.
  `--partition=cpu_short`.
- `SIF_DIR`: where images live. A lab can share one directory; on the NYU
  cluster use the lab's (ask in the lab channel).
- `DATASET_DIR`: the dataset root the configs read.

Everything else in the template already points at `/scratch/$USER`.

## Submitting

In each new shell, `source env.sh` first. Submit with `bin/ja submit`: the
script finds the checkout itself, so it runs from any directory. A symlink —
`mkdir -p ~/.local/bin && ln -s "$(pwd)/bin/ja" ~/.local/bin/ja` — puts a bare
`ja` on PATH (`~/.local/bin` must exist and be on it); the examples below
use `bin/ja`. `scripts/slurm/submit` keeps working directly.

`bin/ja doctor` checks the setup (env.sh, the image, the venv, `$HOME` paths)
before you submit. `bin/ja data fetch <name>` downloads a published collection
into `$DATASET_DIR` (also `scripts/fetch_data.py`); `bin/ja model push <export_dir>
--name <name> --license <spdx>` publishes an exported model and `bin/ja model
fetch <name>` fetches one (docs/design/world-model.md). `bin/ja model export
<checkpoint> <out_dir>` rebuilds the model — compute, so it runs in a job:
`bin/ja submit -- python -m jepa_agent.models.export <checkpoint> <out_dir>`
(on a login node `ja model export` refuses with that command; a new run can
instead export at the end of training with `training.export_weights`).

Slurm options go before `--` and the command after it. `submit`'s own options
are `--sweep`, `--commands FILE`, `--max-parallel N` and `--dry-run`.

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

- `python`, `pytest` and other console scripts come from the checkout's `.venv`.
- Relative command and data paths resolve from the checkout, not from the
  directory `bin/ja` was called in.
- Logs go to `outputs/slurm/%x-%j.out` (`%x-%A_%a.out` for arrays) unless you
  pass `--output`; prep logs to `outputs/slurm/prep-%j.out`.
- Sweeps and command files run as one Slurm array, unthrottled by default —
  Slurm's per-user QOS already bounds how many of your jobs run at once. Pass
  `--max-parallel N` when the array would crowd a shared quota (e.g. many GPU
  tasks while other jobs of yours need the same QOS). Use them instead of
  calling `sbatch` in a loop.
- In a sweep, `key=[a,b]` and quoted values such as `'b="x,y"'` are single
  values, not lists to expand.

## Benchmarks

A suite spec (issue #76; the first is `benchmarks/v0.1/pointmaze-cem.yaml`) pins
the planning entry point and config, the dataset (one revision:
`dataset.revision`, appended to an `hf://` data path), the task file and
checkpoint (sha256-verified before anything is submitted, and again when each
task starts) and the eval seeds. The three path fields (`dataset.data_path`,
`tasks.file`, `checkpoint.path`) may name environment variables as `${NAME}`
— only that form — expanded against the submitting shell, so a committed spec
names no user's directories (`env.sh` sets the variables; `JEPA_ARTIFACTS`
holds the shared, read-only benchmark artifacts), with both the original text
and the expanded path recorded in the manifest and the spec snapshot, so no
job depends on its own environment for them. The dataset revision is resolved
to its immutable commit at submit and every seed runs on that commit, so a
revision that moves later changes nothing a run runs on or names. The spec
must live in the checkout or under the bench root. `ja bench run <spec>`
writes it into the run root as a snapshot, paths already expanded, whose
digest the manifest records, writes the full
`manifest.json` before submitting — a task the scheduler starts the moment the
array exists needs it, and the job ids are filled in once submit answers — and
submits one array, a task per seed, each in its own run directory under
`${BENCH_DIR:-$SCRATCH/jepa-bench}/<suite>/<stamp>/`; `--max-parallel N` caps
that array's concurrency and is recorded in the manifest. Each task stamps an
execution provenance file before its entry starts (the verified digests,
`uv.lock`, the image the job runs, the commit — best-effort — and the start
time) and, right after the entry returns, the end time and the dataset the
manifest pinned at submit — its revision and the commit resolved from it; it
then records its `final_eval/*` metrics, resolved config and that provenance
to `record.json`; a field that cannot be determined is recorded as unavailable,
never guessed. `ja bench table <manifest>` prints mean ± sample SD per metric,
never averaging what it lists instead: missing, duplicate and non-finite runs,
and each metric's gaps (the seeds whose record lacks it);
`--baseline` (a previous `--format json` output plus per-metric thresholds,
e.g. `{"final_eval/success_rate": {"threshold": 0.05, "higher_is_better": true}}`)
adds deltas and regression flags.

A suite evaluates one pinned task set, so its eval seeds don't resample tasks.
GD and MPC start from zeros with no action noise, so their spread over seeds is
GPU nondeterminism only (often exactly 0); CEM samples, so its spread is the
planner's. Two checkpoints compared on the same suite therefore differ by the
model, not by which tasks were drawn.

`BENCH_DIR` is one of the storage paths `env.sh` sets (the template defaults it
to `/scratch/$USER/jepa-bench`), so it is checked against `$HOME` and bound into
the container — the tasks and their records live there. `bench run` hands the
launcher the resolved bench root as `BENCH_DIR`, so the runs are bound into the
container wherever they land, the `$SCRATCH` fallback included.

## What submit does

1. On the login node, it compares a hash of `uv.lock`, `pyproject.toml`,
   `.python-version` and `JEPA_SYNC_ARGS` with the stamp in `.venv/`, and looks
   for the image pinned in `containers/IMAGE` under `SIF_DIR`.
2. If either is stale, a CPU prep job pulls the image and syncs the venv
   (`uv sync --frozen`, inside the image); your job waits for it to succeed.
   A pull took 140 s on Torch.
3. Your job checks the stamp again and runs your command in the image, with
   `--nv` when it has GPUs and the storage paths from `env.sh` bound in.

A running job holds a shared lock on the venv, so a prep job for the same
checkout waits for those jobs to finish. To change dependencies while jobs run,
use a second checkout.

`JEPA_SYNC_ARGS` defaults to `--all-extras --no-extra envs-rope`; the
metaworld and rope extras pin different mujoco versions, so a checkout uses one
or the other.

## The image

`ghcr.io/agentic-learning-ai-lab/jepa-agent-base` holds the OS layer only:
CUDA/cuDNN, FFmpeg 7, the EGL/GL front ends, OSMesa, jemalloc and uv. Python
dependencies live in `.venv`; system libraries and bundled tools live in the
image. `containers/IMAGE` pins its digest; an image update is a PR that changes
that line, and the next `submit` pulls it. Set `SIF` in `env.sh` to use a
specific image file instead.

| variant | use when |
| --- | --- |
| `cuda13.0` (pinned) | the node driver supports CUDA 13 (R580+), which the locked torch build needs |
| `cuda12.8` | older R570 nodes; torch must then come from a CUDA 12 index as well |

GPU rendering needs `MUJOCO_GL=egl` (set in the template). Under Apptainer
`--nv`, the image puts its own glvnd libraries first on the library path and
carries the NVIDIA EGL vendor file, because the node's glvnd libraries need a
newer glibc than the image has.

`containers/README.md` covers building the image and pulling it for Docker.

## Nothing on $HOME

Cluster home directories are small (50 GB and 30k files at NYU), and a full
home breaks logins. The checkout, venv, images, logs, caches and the container's home
all live on scratch. `env.sh` sets one variable per tool:

| variable | holds |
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

Keep credentials in `env.sh` as `WANDB_API_KEY` and `HF_TOKEN`, never
`wandb login` or `hf auth login`, which write under `$HOME`.

Leave `APPTAINER_TMPDIR` unset and `TMPDIR` off scratch: unpacking an image on
NFSv4 scratch fails.

On the NYU cluster, scratch deletes files unused for 60 days. Caches refill;
anything that must last belongs in the project space or on the Hub.

## Troubleshooting

| message or symptom | check |
| --- | --- |
| `source env.sh: set <NAME> on scratch` | `env.sh` not sourced in this shell, or a variable missing |
| `path under $HOME: ...` | the checkout or a path in `env.sh` is under `$HOME` |
| `venv stamp changed or missing; resubmit` | `uv.lock`, `pyproject.toml`, `.python-version` or `JEPA_SYNC_ARGS` changed after submitting; submit again |
| `put %-patterns in the file name` | `--output` has a `%` pattern in its directory |
| dataloader memory grows until the job is killed | `APPTAINERENV_LD_PRELOAD` (jemalloc) removed from `env.sh` |
| GL context errors from mujoco | `MUJOCO_GL` not `egl` on a GPU node (use `osmesa` only on CPU nodes) |

## Running on the host

`scripts/slurm/host_run.sbatch` and `host_run_array.sbatch` run a host `.venv` without the container, for sites without Apptainer; you then provide Python, FFmpeg and GL yourself (see the scripts' headers). `submit` does not use them.
