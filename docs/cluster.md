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
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_CONFIGDIR" "$APPTAINER_HOME"

#    Checkouts and their .venv live on scratch too, never under $HOME.
#    envs-metaworld and envs-rope cannot share a resolution (mujoco==3.3.0 vs
#    >=3.12); drop whichever the job does not need.
uv sync --all-extras --no-extra envs-rope

# 2. Container image: the lab's base image, built by CI from
#    containers/Dockerfile and published on GHCR ("The image" below). Derive
#    the SIF once, to a site-shared location or your own, and point SIF at it.
apptainer pull jepa-agent-base_cuda13.0.sif \
    docker://ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0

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
run the image as is. The image is public, so neither needs a login.

The image's CUDA toolkit matters only for kernels compiled on the node (Warp,
Newton); the torch wheels in `uv.lock` bundle their own CUDA runtime. What has
to match is the node **driver** against that bundled runtime: the current lock
carries torch's CUDA 13 build, so the default image is `cuda13.0` and nodes
need a CUDA 13 capable driver. On an older node, the `cuda12.8` image alone
does not help; torch itself must be installed from a CUDA 12 index.

## Nothing on $HOME

On the NYU cluster `$HOME` is 50 GB and 30k files, and a full home breaks
logins and installs. So the rule is categorical: checkouts, virtual
environments, caches, job output and the container's home all live on
`/scratch/$USER`. `env.sh` points each tool the stack uses at scratch by that
tool's own variable, and only sets variables; the launchers require the three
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
| `CUDA_CACHE_PATH` | CUDA's JIT kernel cache, which host GPU jobs would otherwise put under `~/.nv` |
| `XDG_CACHE_HOME` | everything else that honors XDG (pip, ...) |
| `APPTAINER_CACHEDIR` | pulled layers |
| `TORCHINDUCTOR_CACHE_DIR` | torch.compile generated code |
| `MPLCONFIGDIR` | matplotlib's font cache and settings |
| `APPTAINER_CONFIGDIR` | Apptainer's per-user configuration and remotes |
| `MAMBA_ROOT_PREFIX` | micromamba's package cache, for the host-side library recipes below |
| `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_CONFIG_DIR`, `WANDB_DATA_DIR` | run files, artifacts, settings, staging (credentials go in `env.sh` as `WANDB_API_KEY`, never `wandb login`) |
| `APPTAINER_HOME` | the container's home: Apptainer reads it as the `--home` spec itself, so every `apptainer` call with `env.sh` sourced gets the scratch home, the interactive example included; the launchers' explicit `--home` repeats it |

Pull images in a CPU job. The unpack runs in `APPTAINER_TMPDIR`, else `TMPDIR`,
else `/tmp`, which must be node-local disk with room for the unpacked image;
on Torch's NFSv4 scratch it fails. Torch compute nodes have 78 GB of local
`/tmp`, the login node a 6 GB tmpfs. A pull of the cuda13.0 image took 140 s.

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
Use `APPTAINERENV_*` to pass variables the container runtime scrubs
(`LD_PRELOAD`, `LD_LIBRARY_PATH`).

## Required variables

All live in `env.sh` (from `scripts/torch/env.example.sh`) — **the only file
with machine-specific paths**; commands, checkpoints, and segment files are
repo-relative or `$DATASET_DIR`-based:

| variable | why | symptom when missing |
| --- | --- | --- |
| `SIF` | container image path | job dies in 1 s: `SIF: set SIF to the container image path` |
| `APPTAINER_HOME` | the container's home, on scratch (`--home`) | job dies in 1 s: `APPTAINER_HOME: set APPTAINER_HOME (env.sh): the container home, on scratch` |
| the three Apptainer directories on scratch | the launchers refuse one under `$HOME` | job dies in 1 s: `Apptainer directory under $HOME: ...` |
| a checkout on scratch, not under `$HOME` | with `--home` on scratch the real `$HOME` is not mounted in the container | job dies in 1 s: `submit from a checkout on scratch: $HOME is not mounted in the container (--home)` |
| `APPTAINER_CACHEDIR`, `APPTAINER_CONFIGDIR` | Apptainer's layer cache and per-user configuration, on scratch | job dies in 1 s: `APPTAINER_CACHEDIR: set APPTAINER_CACHEDIR (env.sh): on scratch` (likewise the other) |
| `DATASET_DIR` | dataset root for configs; `uv run python scripts/fetch_data.py fetch <name>` fills it from the Hub, and a site may point it at a shared read-only copy | hydra/dataset errors about `data/<name>` not existing |
| `APPTAINERENV_LD_PRELOAD` | jemalloc, shipped in the image at `/usr/lib/x86_64-linux-gnu/libjemalloc.so.2` | dataloader RSS creeps up over hours → job OOM-killed |
| `MUJOCO_GL=egl` (+`PYOPENGL_PLATFORM=egl`) on GPU nodes; `osmesa` only on CPU-only nodes | headless MuJoCo rendering — EGL uses the GPU (~5 ms/frame); osmesa is software rendering ~200x slower and turns a 50-episode MPPI eval into hours | GL context errors from mujoco |

FFmpeg and OSMesa come from the image, which sets `PATH` and `LD_LIBRARY_PATH`
for its own FFmpeg prefix, so `env.sh` sets neither for containerized jobs.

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
