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
#    containers/Dockerfile and published on GHCR ("The image" below). Derive
#    the SIF once, to a site-shared location or your own, and point SIF at it.
apptainer pull jepa-agent-base_cuda13.0.sif \
    docker://ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0

# 3. Personal environment: copy the template, fill in paths, source it.
cp scripts/torch/env.example.sh env.sh   # env.sh is git-ignored
$EDITOR env.sh
source env.sh
```

## The image

`containers/Dockerfile` is the OS layer and nothing else: a CUDA/cuDNN devel
base, a minimal FFmpeg 7 built from source under `/opt/ffmpeg` (its libraries
depend on nothing outside glibc and libgcc_s, so nothing on the library path shadows the
driver's EGL; no zlib, so H.264 mp4 decodes but PNG codecs and mp4 files with a
compressed `moov` atom do not), jemalloc, the EGL/GL front ends and OSMesa. The OCI image is the artifact. The `build-image` workflow builds one
per variant on every change to the recipe, checks it under Docker and, derived
into a SIF, under Apptainer, and publishes it as
`ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>`; pull requests
build and check only.

Under Apptainer, `--nv` binds the node's glvnd front ends (`libEGL.so.1`,
`libGLdispatch.so.0`) into the container beside the driver libraries. On the
NYU cluster they are built against a newer glibc than the image's, so the image
puts its own system library directory first on `LD_LIBRARY_PATH` and carries the
NVIDIA EGL vendor file (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`) that lets
glvnd reach the driver's `libEGL_nvidia`, which `--nv` does bind. With that,
`MUJOCO_GL=egl` renders on the GPU inside the image (verified on an L40S node).

| tag | base | use when |
| --- | --- | --- |
| `cuda13.0` (default) | `nvidia/cuda:13.0.1-cudnn-devel-ubuntu22.04` | the node driver supports CUDA 13 (R580+): what the locked torch build needs |
| `cuda12.8` | `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04` | an R570 node that cannot run CUDA 13; then torch must come from a CUDA 12 index into the `.venv`, since the locked build will not load |

Each variant also carries `<variant>-YYYYMMDD` and `<variant>-<sha>` tags for
finding a build; tags move when a build is repeated. To reproduce, pin the
image digest the publish job prints in its summary
(`apptainer pull <name>.sif docker://ghcr.io/...@sha256:<digest>`), and record
the SIF's sha256 with the run.

Clusters run the SIF: `apptainer pull <name>.sif docker://ghcr.io/...:<tag>`
derives it from the image, and a site keeps one shared copy so nobody pulls
5 GB twice (on the NYU cluster the lab's project space holds one; ask in the
lab channel for the path). Docker users, on a workstation or a cloud queue,
run the image as is. Until the repository is public the package is private:
`apptainer registry login --username <github-user> docker://ghcr.io` once,
with a token that has `read:packages`.

The image's CUDA toolkit matters only for kernels compiled on the node (Warp,
Newton); the torch wheels in `uv.lock` bundle their own CUDA runtime. What has
to match is the node **driver** against that bundled runtime: the current lock
carries torch's CUDA 13 build, so the default image is `cuda13.0` and nodes
need a CUDA 13 capable driver. On an older node, the `cuda12.8` image alone
does not help; torch itself must be installed from a CUDA 12 index.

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
| `SINGULARITYENV_LD_PRELOAD` | jemalloc, shipped in the image at `/usr/lib/x86_64-linux-gnu/libjemalloc.so.2` | dataloader RSS creeps up over hours → job OOM-killed |
| `MUJOCO_GL=egl` (+`PYOPENGL_PLATFORM=egl`) on GPU nodes; `osmesa` only on CPU-only nodes | headless MuJoCo rendering — EGL uses the GPU (~5 ms/frame); osmesa is software rendering ~200x slower and turns a 50-episode MPPI eval into hours | GL context errors from mujoco |

FFmpeg and OSMesa come from the image, which sets `PATH` and `LD_LIBRARY_PATH`
for its own FFmpeg prefix, so `env.sh` sets neither for containerized jobs.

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
