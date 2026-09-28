# Cluster environment for containerized runs (SLURM + Singularity).
# Copy to the repo root as env.sh (git-ignored), fill in the paths, then
# `source env.sh` once per shell before submitting jobs.
# docs/cluster.md explains each entry and the failure mode when it is missing.

# Container image: the lab's base image (docs/cluster.md, "The image"). Fetch
# it once and point SIF at the file:
#   uv run hf download agentic-learning-ai-lab/jepa-agent-images \
#       jepa-agent-base_cuda12.8.sif jepa-agent-base_cuda12.8.sif.sha256 --local-dir .
# Sites may keep one shared copy; use that path here instead of your own.
export SIF=/path/to/jepa-agent-base_cuda12.8.sif

# Dataset root: dataset configs resolve ${oc.env:DATASET_DIR}/<dataset>.
export DATASET_DIR=/path/to/datasets

# jemalloc, preloaded inside the container; the image ships it. Without it
# glibc's malloc retains video-decode buffers and long dataloader runs creep
# toward the job's memory limit.
export SINGULARITYENV_LD_PRELOAD=/opt/env/lib/libjemalloc.so.2

# Headless mujoco rendering (mujoco envs only). On GPU nodes use EGL: it renders
# on the GPU (~5 ms/frame), while osmesa is software rendering ~200x slower —
# enough to turn a 50-episode MPPI eval into a multi-hour job. Set osmesa only
# on CPU-only nodes without a working EGL (the image provides libOSMesa).
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
