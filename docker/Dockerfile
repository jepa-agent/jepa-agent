# The OS layer for cluster jobs (docs/cluster.md): CUDA and cuDNN, FFmpeg 7,
# OSMesa and EGL front ends, jemalloc. No Python environment: jobs run the
# checkout's own uv .venv inside this image, so a dependency change never
# rebuilds it. Built and published by .github/workflows/image.yml as
#   ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>
ARG BASE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
FROM ${BASE}

LABEL org.opencontainers.image.source="https://github.com/agentic-learning-ai-lab/jepa-agent" \
      org.opencontainers.image.description="jepa-agent cluster base: CUDA, FFmpeg 7, OSMesa/EGL, jemalloc; no Python env" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive

# EGL and GL front ends for headless MuJoCo (the driver's EGL arrives through
# --nv), OSMesa for CPU-only nodes, and what git and uv need to run.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git bzip2 \
      libegl1 libgl1 libgles2 libglvnd0 libosmesa6 \
 && rm -rf /var/lib/apt/lists/*

# FFmpeg 7 (torchcodec decodes are verified against it) and jemalloc from
# conda-forge, in a prefix that holds only these two and their libraries.
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /usr/local bin/micromamba \
 && /usr/local/bin/micromamba create -y -p /opt/env -c conda-forge 'ffmpeg=7' jemalloc \
 && /usr/local/bin/micromamba clean -a -y \
 && rm -rf /root/.mamba

# Appended, not prepended: the image ships no other FFmpeg, and torch's bundled
# CUDA libraries resolve through their own rpaths.
ENV PATH=/opt/env/bin:${PATH} \
    LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}/opt/env/lib
