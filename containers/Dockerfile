# The jepa-agent cluster base image: the OS layer for containerized jobs
# (docs/cluster.md). A CUDA/cuDNN devel base, FFmpeg 7 and jemalloc under
# /opt/env, the EGL/GL front ends and OSMesa. No Python environment: jobs run
# the checkout's own uv .venv inside it, so a dependency change never rebuilds
# the image. Two variants differ only in the base, chosen by the node driver.
#
# The OCI image is the artifact: .github/workflows/build-image.yml builds it,
# checks it under both Docker and Apptainer, and publishes it as
#   ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>
# Clusters derive the SIF from it (apptainer pull docker://...); Docker users
# run it as is.
ARG BASE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
FROM ${BASE}

LABEL org.opencontainers.image.title="jepa-agent base image" \
      org.opencontainers.image.source="https://github.com/agentic-learning-ai-lab/jepa-agent" \
      org.opencontainers.image.description="jepa-agent cluster base: CUDA/cuDNN, FFmpeg 7, OSMesa/EGL, jemalloc; no Python env" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive
# A pipeline in a RUN step fails when any stage fails, not only the last one.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# EGL through --gpus needs the graphics capability; the CUDA base asks for
# compute and utility only. Apptainer's --nv ignores this and is unaffected.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# EGL and GL front ends for headless MuJoCo (the driver's EGL arrives through
# --nv or --gpus), OSMesa for CPU-only nodes, and what git and uv need to run.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git bzip2 \
      libegl1 libgl1 libgles2 libglvnd0 libosmesa6 \
 && rm -rf /var/lib/apt/lists/*

# FFmpeg 7 (torchcodec decodes are verified against it) and jemalloc from
# conda-forge, in a prefix that holds only these two and their libraries.
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /tmp bin/micromamba \
 && MAMBA_ROOT_PREFIX=/tmp/mamba-root /tmp/bin/micromamba create -y -p /opt/env -c conda-forge 'ffmpeg=7' jemalloc \
 && rm -rf /tmp/mamba-root /tmp/bin \
 && /opt/env/bin/ffmpeg -version | head -1 \
 && test -f /opt/env/lib/libjemalloc.so.2

# Appended, not prepended: the image ships no other FFmpeg, and torch's bundled
# CUDA libraries resolve through their own rpaths. Apptainer imports these ENV
# values when it derives the SIF.
ENV PATH=/opt/env/bin:${PATH} \
    LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}/opt/env/lib
