# Cluster environment for containerized runs (SLURM + Apptainer).
# Copy to the repo root as env.sh (git-ignored), fill in the paths, then
# `source env.sh` once per shell before submitting jobs.
# docs/cluster.md explains each entry and the failure mode when it is missing.

# Container image: the lab's base image (docs/cluster.md, "The image"). Derive
# the SIF once and point SIF at the file:
#   apptainer pull jepa-agent-base_cuda13.0.sif \
#       docker://ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0
# Sites may keep one shared copy; use that path here instead of your own.
export SIF=/path/to/jepa-agent-base_cuda13.0.sif

# Dataset root: dataset configs resolve ${oc.env:DATASET_DIR}/<dataset>.
export DATASET_DIR=/path/to/datasets

# Caches and scratch: never on $HOME. The NYU cluster's home is 50 GB and 30k
# files, and a full home breaks logins and installs; scratch is 5 TB, purged 60
# days after last access, which is what a cache is for. Everything below
# propagates into jobs and into the container. Each tool is pointed at scratch by
# its own variable; the XDG config and data homes are left alone on purpose, since
# moving them hides existing git and uv configuration. This file only sets variables.
# Check with `myquota`, never `du`.
export CACHE_ROOT=/scratch/$USER/.cache
export UV_CACHE_DIR=$CACHE_ROOT/uv               # uv's package cache
export UV_PYTHON_INSTALL_DIR=$CACHE_ROOT/uv-python
export UV_PYTHON_PREFERENCE=only-managed          # a host-symlinked python breaks inside the container
export HF_HOME=$CACHE_ROOT/huggingface            # Hub downloads, hf:// data paths, fetched collections' cache
export TORCH_HOME=$CACHE_ROOT/torch               # torch.hub weights (DINOv2)
export TRITON_CACHE_DIR=$CACHE_ROOT/triton        # compiled kernels
export CUDA_CACHE_PATH=$CACHE_ROOT/nv             # CUDA's JIT cache (host GPU jobs; default ~/.nv)
export TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor  # torch.compile generated code
export XDG_CACHE_HOME=$CACHE_ROOT                 # everything else that honors XDG (pip, ...)
export MPLCONFIGDIR=$CACHE_ROOT/matplotlib        # matplotlib's font cache and settings
export APPTAINER_CACHEDIR=$CACHE_ROOT/apptainer   # pulled layers
# APPTAINER_TMPDIR stays unset (and TMPDIR must not point at scratch): pulls and
# builds unpack in node-local /tmp, since an NFSv4 scratch refuses the unpack.
# If you set it in an older env.sh, remove it.
export APPTAINER_CONFIGDIR=/scratch/$USER/.apptainer  # its per-user configuration and remotes
export MAMBA_ROOT_PREFIX=$CACHE_ROOT/micromamba    # micromamba's package cache, for the host-side recipes
export WANDB_DIR=/scratch/$USER/wandb             # run files
export WANDB_CACHE_DIR=$CACHE_ROOT/wandb          # artifacts
export WANDB_CONFIG_DIR=/scratch/$USER/.config/wandb  # settings
export WANDB_DATA_DIR=/scratch/$USER/.local/share/wandb  # upload staging
# Credentials: set WANDB_API_KEY here (env.sh is git-ignored and should be
# mode 0600, SECURITY.md) rather than running `wandb login`, which writes ~/.netrc.
# export WANDB_API_KEY=
# Hub credentials for gated or private collections, the same way (never `hf auth login`).
# export HF_TOKEN=
# The container's home: the launchers pass --home, so the home a job sees is on scratch.
export APPTAINER_HOME=/scratch/$USER/apptainer-home
# The launchers require the Apptainer variables and create their directories; every other tool creates its own.

# jemalloc, preloaded inside the container; the image ships it. Without it
# glibc's malloc retains video-decode buffers and long dataloader runs creep
# toward the job's memory limit.
export APPTAINERENV_LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2

# Headless mujoco rendering (mujoco envs only). On GPU nodes use EGL: it renders
# on the GPU (~5 ms/frame), while osmesa is software rendering ~200x slower —
# enough to turn a 50-episode MPPI eval into a multi-hour job. Set osmesa only
# on CPU-only nodes without a working EGL (the image provides libOSMesa).
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
