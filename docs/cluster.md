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

# 2. Container image: the lab's base image, built by CI from
#    containers/jepa-agent-base.def and published on the Hub ("The image"
#    below). Fetch it once, to a site-shared location or your own, check it,
#    and point SIF at the file.
uv run hf download agentic-learning-ai-lab/jepa-agent-images \
    jepa-agent-base_cuda12.8.sif jepa-agent-base_cuda12.8.sif.sha256 --local-dir .
sha256sum -c jepa-agent-base_cuda12.8.sif.sha256

# 3. Personal environment: copy the template, fill in paths, source it.
cp scripts/torch/env.example.sh env.sh   # env.sh is git-ignored
$EDITOR env.sh
source env.sh
```

## The image

`containers/jepa-agent-base.def` is the OS layer and nothing else: a
CUDA/cuDNN devel base from Docker Hub, FFmpeg 7 and jemalloc under `/opt/env`,
the EGL/GL front ends and OSMesa. The `build-image` workflow builds one SIF per
variant on every change to the recipe and publishes it with a checksum to the
Hub repo `agentic-learning-ai-lab/jepa-agent-images`; pull requests only build
and smoke-test.

| file | base | use when |
| --- | --- | --- |
| `jepa-agent-base_cuda12.8.sif` | `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04` | the node driver supports CUDA 12.8 (R570+) |
| `jepa-agent-base_cuda13.0.sif` | `nvidia/cuda:13.0.1-cudnn-devel-ubuntu22.04` | the node driver supports CUDA 13 (R580+) |

The Hub versions every upload, so a run you intend to reproduce records the
image's checksum (or the Hub revision it came from) with the run. To build by
hand instead, `apptainer build --build-arg BASE=<base> out.sif
containers/jepa-agent-base.def`.

The image's CUDA toolkit matters only for kernels compiled on the node (Warp,
Newton); the torch wheels in `uv.lock` bundle their own CUDA runtime. What has
to match is the node **driver** against that bundled runtime: the current lock
carries torch's CUDA 13 build, so nodes need a CUDA 13 capable driver, or
install torch from a CUDA 12 index into the `.venv`.

A site keeps one shared copy of the `.sif` so nobody downloads 4 GB twice (on
the NYU cluster the lab's project space holds one; ask in the lab channel for
the path). A Docker variant of the same recipe can come later for cloud use;
the cluster path is Apptainer.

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
| `DATASET_DIR` | dataset root for configs | hydra/dataset errors about `data/<name>` not existing |
| `SINGULARITYENV_LD_PRELOAD` | jemalloc, shipped in the image at `/opt/env/lib/libjemalloc.so.2` | dataloader RSS creeps up over hours → job OOM-killed |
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
