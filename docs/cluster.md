# Running on a cluster (SLURM + Apptainer + uv)

Three layers, each owning one thing:

| layer | owns | reproducibility unit |
| --- | --- | --- |
| **uv** | Python interpreter + packages | `uv.lock` |
| **Apptainer** | OS userland (glibc, CUDA, FFmpeg, OSMesa) | the SIF image |
| **SLURM** | scheduling | the sbatch launchers in `scripts/torch/` |

The container is generic — no Python env baked in. Jobs run the repo's own
`.venv` inside it, so adding a dependency is `uv lock && uv sync`, never an
image rebuild.

## One-time setup

```bash
# 1. Personal environment first: copy the template, fill in the paths, source
#    it. It puts every cache on scratch ("Nothing on $HOME" below), which the
#    next step needs. env.sh is git-ignored.
cp scripts/torch/env.example.sh env.sh && chmod 600 env.sh   # it may hold a W&B key
$EDITOR env.sh
source env.sh
#    The Apptainer directories env.sh names, for interactive use before the first
#    job (the launchers create them for jobs):
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$APPTAINER_CONFIGDIR" "$APPTAINER_HOME"

#    Checkouts and their .venv live on scratch too, never under $HOME.
#    envs-metaworld and envs-rope cannot share a resolution (mujoco==3.3.0 vs
#    >=3.12); drop whichever the job does not need.
uv sync --all-extras --no-extra envs-rope

# 2. Container image: any CUDA devel image matching the torch build in uv.lock
#    (currently cuda12.2 / Ubuntu 22.04). The NYU cluster provides one at
#    /share/apps/images/ (pre-filled in the env.sh template); elsewhere:
#    apptainer pull docker://nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04

```

## Nothing on $HOME

On the NYU cluster `$HOME` is 50 GB and 30k files, and a full home breaks
logins and installs. So the rule is categorical: checkouts, virtual
environments, caches, job output and the container's home all live on
`/scratch/$USER`. `env.sh` points each tool the stack uses at scratch by that
tool's own variable, and only sets variables; the launchers require the four
Apptainer variables and create their directories, since an unset one would send
Apptainer back to `$HOME`; every other tool creates its own. The one-time setup
creates them once for interactive use, since a missing `APPTAINER_HOME` makes
Apptainer fall back to its session home. The runtime is
Apptainer, which the launchers call by name (on the NYU cluster `singularity` is
its compatibility alias); SingularityCE reads `SINGULARITY_*` variables instead
and is not covered. The settings propagate into
jobs (the submission environment) and into the container (Apptainer passes the
host environment through; an image's own `ENV` can still override a host
export, which is why the launchers also give the container a scratch home).
The XDG config and data homes are deliberately not moved: relocating them hides
existing git and uv configuration.

| variable | what it moves |
| --- | --- |
| `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` | uv's packages and interpreters |
| `HF_HOME` | Hub downloads, `hf://` data paths, fetched collections' cache |
| `TORCH_HOME` | torch.hub weights (DINOv2) |
| `TRITON_CACHE_DIR` | compiled kernels |
| `XDG_CACHE_HOME` | everything else that honors XDG (pip, ...) |
| `APPTAINER_CACHEDIR`, `APPTAINER_TMPDIR` | pulled layers, build scratch |
| `TORCHINDUCTOR_CACHE_DIR` | torch.compile generated code |
| `MPLCONFIGDIR` | matplotlib's font cache and settings |
| `APPTAINER_CONFIGDIR` | Apptainer's per-user configuration and remotes |
| `MAMBA_ROOT_PREFIX` | micromamba's package cache, for the host-side library recipes below |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_CONFIG_DIR`, `WANDB_DATA_DIR` | run files, artifacts, settings, staging (credentials go in `env.sh` as `WANDB_API_KEY`, never `wandb login`) |
| `APPTAINER_HOME` | the container's home: Apptainer reads it as the `--home` spec itself, so every `apptainer` call with `env.sh` sourced gets the scratch home, the interactive example included; the launchers' explicit `--home` repeats it |

Check usage with `myquota`, never with `du` on home. Scratch is purged 60 days
after last access, which is what a cache is for; anything that must survive
goes to the project space or the Hub.

## Submitting jobs

Launchers live in `scripts/torch/` (always committed, never gitignored); each
one's usage is in its header.

Single job — copy the template, edit the `#SBATCH` header and the command:

```bash
cp scripts/torch/job.example.sbatch my_run.sbatch && $EDITOR my_run.sbatch
sbatch my_run.sbatch
```

N similar jobs (eval sweeps, per-shard work) — write one command per line to
a manifest and submit **one array** via `container_run_array.sbatch`, never a
`sbatch` loop; failed tasks resubmit by index (`--array=3,17`).

The submission environment propagates into the job and the container;
`SINGULARITYENV_*` covers what the container runtime scrubs (`LD_PRELOAD`,
`LD_LIBRARY_PATH`).

## Required variables

All live in `env.sh` (from `scripts/torch/env.example.sh`) — **the only file
with machine-specific paths**; commands, checkpoints, and segment files are
repo-relative or `$DATASET_DIR`-based:

| variable | why | symptom when missing |
| --- | --- | --- |
| `SIF` | container image path | job dies in 1 s: `SIF: set SIF to the container image path` |
| `APPTAINER_HOME` | the container's home, on scratch (`--home`) | job dies in 1 s: `APPTAINER_HOME: set APPTAINER_HOME (env.sh): the container home, on scratch` |
| a checkout on scratch, not under `$HOME` | with `--home` on scratch the real `$HOME` is not mounted in the container | job dies in 1 s: `submit from a checkout on scratch: $HOME is not mounted in the container (--home)` |
| `APPTAINER_TMPDIR`, `APPTAINER_CACHEDIR`, `APPTAINER_CONFIGDIR` | Apptainer's build scratch, layer cache and per-user configuration, on scratch | job dies in 1 s: `APPTAINER_TMPDIR: set APPTAINER_TMPDIR (env.sh): on scratch` (likewise the other two) |
| `DATASET_DIR` | dataset root for configs | hydra/dataset errors about `data/<name>` not existing |
| `SINGULARITYENV_LD_PRELOAD` | jemalloc in the container | dataloader RSS creeps up over hours → job OOM-killed |
| `MUJOCO_GL=egl` (+`PYOPENGL_PLATFORM=egl`) on GPU nodes; `osmesa` only on CPU-only nodes | headless MuJoCo rendering — EGL uses the GPU (~5 ms/frame); osmesa is software rendering ~200x slower and turns a 50-episode MPPI eval into hours | GL context errors from mujoco |

FFmpeg and OSMesa themselves come from the image — decode output is
bitwise-identical to FFmpeg 7 (verified on the PushT mp4s), so no
`LD_LIBRARY_PATH` is needed for containerized jobs.

## Running on the host (outside the container)

Compute/login nodes typically lack FFmpeg and GL entirely, so `.venv` Python
on the bare host cannot decode video or render. For interactive debugging
either run inside the container (`apptainer exec $SIF .venv/bin/python ...`)
or provide the libraries once via conda-forge (with `env.sh` sourced, so
micromamba's package cache lands on scratch):

```bash
micromamba create -p <prefix>/ffmpeg-env -c conda-forge 'ffmpeg=7' jemalloc
micromamba create -p <prefix>/osmesa-env -c conda-forge 'mesalib=21'
export LD_LIBRARY_PATH=<prefix>/ffmpeg-env/lib:<prefix>/osmesa-env/lib
```

Containerized batch jobs never need this; the host launchers (`host_run.sbatch`,
`host_run_array.sbatch`) do, and they inherit the cache settings from `env.sh` but
not the container's scratch home.
