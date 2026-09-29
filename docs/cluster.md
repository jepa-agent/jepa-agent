# Running on a cluster (SLURM + Singularity + uv)

Three layers, each owning one thing:

| layer | owns | reproducibility unit |
| --- | --- | --- |
| **uv** | Python interpreter + packages | `uv.lock` |
| **Singularity** | OS userland (glibc, CUDA, FFmpeg, OSMesa) | the SIF image |
| **SLURM** | scheduling | the sbatch launchers in `scripts/torch/` |

The container is generic — no Python env baked in. Jobs run the repo's own
`.venv` inside it, so adding a dependency is `uv lock && uv sync`, never an
image rebuild.

## One-time setup

```bash
# 1. Keep uv's caches off $HOME if it has a quota — user-level, on the same
#    filesystem as your checkouts (they are shared across projects; the .venv
#    itself stays in the repo). only-managed makes the venv use a uv-managed
#    interpreter (a host-symlinked python breaks inside the container).
export UV_CACHE_DIR=/scratch/$USER/.cache/uv
export UV_PYTHON_INSTALL_DIR=/scratch/$USER/.cache/uv-python
export UV_PYTHON_PREFERENCE=only-managed
#    envs-metaworld and envs-rope cannot share a resolution (mujoco==3.3.0 vs
#    >=3.12); drop whichever the job does not need.
uv sync --all-extras --no-extra envs-rope

# 2. Container image: any CUDA devel image matching the torch build in uv.lock
#    (currently cuda12.2 / Ubuntu 22.04). The NYU cluster provides one at
#    /share/apps/images/ (pre-filled in the env.sh template); elsewhere:
#    singularity pull docker://nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04

# 3. Personal environment: copy the template, fill in paths, source it.
cp scripts/torch/env.example.sh env.sh   # env.sh is git-ignored
$EDITOR env.sh
source env.sh
```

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
| `DATASET_DIR` | dataset root for configs; `uv run python scripts/fetch_data.py fetch <name>` fills it from the Hub, and a site may point it at a shared read-only copy | hydra/dataset errors about `data/<name>` not existing |
| `SINGULARITYENV_LD_PRELOAD` | jemalloc in the container | dataloader RSS creeps up over hours → job OOM-killed |
| `MUJOCO_GL=egl` (+`PYOPENGL_PLATFORM=egl`) on GPU nodes; `osmesa` only on CPU-only nodes | headless MuJoCo rendering — EGL uses the GPU (~5 ms/frame); osmesa is software rendering ~200x slower and turns a 50-episode MPPI eval into hours | GL context errors from mujoco |

FFmpeg and OSMesa themselves come from the image — decode output is
bitwise-identical to FFmpeg 7 (verified on the PushT mp4s), so no
`LD_LIBRARY_PATH` is needed for containerized jobs.

## Running on the host (outside the container)

Compute/login nodes typically lack FFmpeg and GL entirely, so `.venv` Python
on the bare host cannot decode video or render. For interactive debugging
either run inside the container (`singularity exec $SIF .venv/bin/python ...`)
or provide the libraries once via conda-forge:

```bash
micromamba create -p <prefix>/ffmpeg-env -c conda-forge 'ffmpeg=7' jemalloc
micromamba create -p <prefix>/osmesa-env -c conda-forge 'mesalib=21'
export LD_LIBRARY_PATH=<prefix>/ffmpeg-env/lib:<prefix>/osmesa-env/lib
```

Batch jobs never need this — they are always containerized.
