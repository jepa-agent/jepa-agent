# shellcheck shell=bash
# Cluster environment for containerized runs (SLURM + Apptainer).
# Copy to the repo root as env.sh (git-ignored), fill in the paths, then
# `source env.sh` once per shell before submitting jobs.
# docs/cluster.md explains each entry and the failure mode when it is missing.

# submit resolves containers/IMAGE into this directory; sites can share it.
export SIF_DIR=/scratch/$USER/images
# Optional existing site copy or custom image (must contain uv for preparation):
# export SIF=/path/to/custom.sif
# A lab can share one read-only SIF_DIR; the first pull of a new image needs a writer.
# Slurm reads these for every sbatch call, prep jobs included:
# replace the uppercase placeholders with your site's names
# export SBATCH_ACCOUNT=ACCOUNT
export SBATCH_PARTITION=GPU_PARTITION
# CPU partition for the short prep job (pull and venv sync):
export JEPA_PREP_SBATCH_ARGS="--partition=CPU_PARTITION --time=00:30:00"
# Whitespace-separated arguments, without shell quoting or expansion.
export JEPA_SYNC_ARGS="--all-extras --no-extra envs-isaaclab"

# Dataset root: dataset configs resolve ${oc.env:DATASET_DIR}/<dataset>, one
# LeRobot v3.0 collection each. `bin/ja data fetch <name>` downloads one here;
# on a shared cluster, use the lab's converted copy (ask for its path).
export DATASET_DIR=/path/to/datasets

# Caches and scratch: never on $HOME. Set every path for your site.
# The XDG config/data homes are left alone to preserve git/uv configuration.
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
# Leave APPTAINER_TMPDIR unset and TMPDIR off scratch: image pulls unpack in
# node-local /tmp, since unpacking on NFSv4 scratch fails. Remove an old export.
export APPTAINER_CONFIGDIR=/scratch/$USER/.apptainer  # its per-user configuration and remotes
export MAMBA_ROOT_PREFIX=$CACHE_ROOT/micromamba    # micromamba's package cache, for the host-side recipes
export WANDB_DIR=/scratch/$USER/wandb             # run files
export WANDB_CACHE_DIR=$CACHE_ROOT/wandb          # artifacts
export WANDB_CONFIG_DIR=/scratch/$USER/.config/wandb  # settings
export WANDB_DATA_DIR=/scratch/$USER/.local/share/wandb  # upload staging
# Shared, read-only benchmark artifacts: checkpoints and task files pinned by suites.
export JEPA_ARTIFACTS=/path/to/shared/artifacts
# ja bench run roots: runs, spec snapshots and records (${BENCH_DIR:-$SCRATCH/jepa-bench}).
export BENCH_DIR=/scratch/$USER/jepa-bench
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
