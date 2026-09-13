# Cluster environment for containerized runs (SLURM + Singularity).
# Copy to the repo root as env.sh (git-ignored), fill in the paths, then
# `source env.sh` once per shell before submitting jobs.
# docs/cluster.md explains each entry and the failure mode when it is missing.

# Container image: a CUDA/cuDNN devel image matching the torch build in
# uv.lock (currently CUDA 12.2 / Ubuntu 22.04). The Ubuntu image already
# ships FFmpeg's libraries (torchcodec) and OSMesa (headless mujoco) — no
# extra library paths are needed inside the container. The path below is the
# NYU cluster's shared copy; elsewhere, point at your own image
# (e.g. singularity pull docker://nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04).
export SIF=/share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif

# Dataset root: dataset configs resolve ${oc.env:DATASET_DIR}/<dataset>.
export DATASET_DIR=/path/to/datasets

# jemalloc, preloaded inside the container (the image does not ship it).
# Without it glibc's malloc retains video-decode buffers and long dataloader
# runs creep toward the job's memory limit. Get it once with:
#   curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
#   bin/micromamba create -p /scratch/$USER/.cache/jemalloc-env -c conda-forge jemalloc
export SINGULARITYENV_LD_PRELOAD=/scratch/$USER/.cache/jemalloc-env/lib/libjemalloc.so.2

# Headless mujoco rendering (mujoco envs only). On GPU nodes use EGL: it renders
# on the GPU (~5 ms/frame), while osmesa is software rendering ~200x slower —
# enough to turn a 50-episode MPPI eval into a multi-hour job. Set osmesa only
# on CPU-only nodes without a working EGL (the image provides libOSMesa).
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
