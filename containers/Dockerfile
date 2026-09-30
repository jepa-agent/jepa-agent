# The jepa-agent cluster base image: the OS layer for containerized jobs
# (docs/cluster.md). A CUDA/cuDNN devel base, a minimal FFmpeg 7 built from
# source, jemalloc, the EGL/GL front ends and OSMesa. No Python environment:
# jobs run the checkout's own uv .venv inside it, so a dependency change never
# rebuilds the image. Two variants differ only in the base, chosen by the node
# driver.
#
# The OCI image is the artifact: .github/workflows/build-image.yml builds it,
# checks it under both Docker and Apptainer, and publishes it as
#   ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>
# Clusters derive the SIF from it (apptainer pull docker://...); Docker users
# run it as is.

# Stage 1: FFmpeg 7 with no external libraries (--disable-autodetect turns off
# every library configure would otherwise pick up from installed headers), so
# its shared libraries pull in nothing outside glibc and libgcc_s. A distribution or conda build brings its own libEGL,
# libGL and libva, which would sit on LD_LIBRARY_PATH ahead of the driver's
# and break headless rendering. torchcodec needs only the libav* libraries;
# encoders come from the imageio-ffmpeg wheel.

# Declared before the first FROM so both stages see it (a later ARG is stage-local).
ARG BASE=nvidia/cuda:13.0.1-cudnn-devel-ubuntu22.04

FROM ubuntu:22.04 AS ffmpeg
ARG FFMPEG_VERSION=7.1.3
ARG FFMPEG_SHA256=f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils build-essential nasm pkg-config \
 && rm -rf /var/lib/apt/lists/*
RUN curl -sSfL -o /tmp/ffmpeg.tar.xz "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" \
 && echo "${FFMPEG_SHA256}  /tmp/ffmpeg.tar.xz" | sha256sum -c - \
 && mkdir -p /tmp/ffmpeg && tar -xJf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1 \
 && cd /tmp/ffmpeg \
 && ./configure --prefix=/opt/ffmpeg --enable-shared --disable-static --enable-pic \
      --disable-autodetect \
      --disable-doc --disable-ffplay --disable-sdl2 --disable-xlib --disable-libxcb \
      --disable-vaapi --disable-vdpau --disable-opengl --disable-alsa \
 && make -j"$(nproc)" && make install \
 && rm -rf /tmp/ffmpeg /tmp/ffmpeg.tar.xz

# Static uv binary, pinned independently of the base and Python dependencies.
FROM ubuntu:22.04 AS uv
ARG UV_VERSION=0.12.21
ARG UV_SHA256=d69d543a55ec9cdf9d3d9f2648b0a161847e3dbddc477e3be6b5813a6d46f639
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
 && curl -sSfL -o /tmp/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-musl.tar.gz" \
 && echo "${UV_SHA256}  /tmp/uv.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/uv.tar.gz -C /tmp

# Stage 2: the image.
FROM ${BASE}

LABEL org.opencontainers.image.title="jepa-agent-base" \
      org.opencontainers.image.source="https://github.com/agentic-learning-ai-lab/jepa-agent" \
      org.opencontainers.image.documentation="https://github.com/agentic-learning-ai-lab/jepa-agent/blob/main/containers/README.md" \
      org.opencontainers.image.description="OS layer for jepa-agent jobs: CUDA/cuDNN, FFmpeg 7, EGL/OSMesa and jemalloc. No Python environment; jobs run a jepa-agent checkout's .venv inside it." \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive
# A pipeline in a RUN step fails when any stage fails, not only the last one.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# EGL through --gpus needs the graphics capability; the CUDA base asks for
# compute and utility only. Apptainer's --nv ignores this and is unaffected.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# EGL and GL front ends for headless MuJoCo (the driver's EGL arrives through
# --nv or --gpus), OSMesa for CPU-only nodes, jemalloc, and what git and uv need.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git \
      libjemalloc2 libegl1 libgl1 libgles2 libglvnd0 libosmesa6 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /tmp/uv-x86_64-unknown-linux-musl/uv /usr/local/bin/uv

COPY --from=ffmpeg /opt/ffmpeg /opt/ffmpeg
# A 1.8 KB H.264 clip (8 frames, 64x64, from the test suite's encoder) for the checks.
COPY fixtures/probe-h264.mp4 /opt/ffmpeg/share/probe-h264.mp4

# The FFmpeg prefix is appended: it holds only the libav* and libsw* libraries, and
# torch's bundled CUDA libraries resolve through their own rpaths. The system library
# directory is prepended, see the glvnd note below. Apptainer imports these ENV values
# when it derives the SIF. Set before the check below, which needs them to run the
# binary and resolve its libraries.
# Apptainer's --nv binds the node's glvnd front ends (libEGL.so.1, libGLdispatch.so.0)
# into /.singularity.d/libs next to the driver libraries, built against the node's
# glibc, which may be newer than the image's; the image's own front ends must win, so
# the system library directory leads LD_LIBRARY_PATH. glvnd then finds the driver's EGL
# through this vendor file, which --nv does not provide; under Docker the NVIDIA container
# toolkit mounts its own copy over it.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
 && printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
ENV PATH=/opt/ffmpeg/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}:/opt/ffmpeg/lib

# Every FFmpeg library depends on nothing outside glibc, libgcc_s and the prefix itself: no
# GL, no VA-API, no zlib (so PNG codecs and compressed MOV atoms are out; the
# datasets are H.264 mp4). The allowlist is anchored on the resolved path, so a
# name that merely contains "librt" or "libm" is not waved through (grep's exit 1,
# no match, is the good case; exit 2, a broken pattern, fails the build). The check
# then decodes a real H.264 clip through swscale to RGB and checks the frame bytes,
# and round-trips the built-in MPEG-4 encoder.
RUN uv --version \
 && test -e /opt/ffmpeg/lib/libavcodec.so.61 \
 && all="$(ldd /opt/ffmpeg/lib/lib*.so.[0-9]*)" \
 && test -n "$all" \
 && deps="$(printf '%s\n' "$all" | grep '=>' \
      | { grep -vE '=> /(usr/)?lib/x86_64-linux-gnu/lib(c|m|pthread|dl|rt|gcc_s)\.so\.[0-9]+ |=> /opt/ffmpeg/lib/'; test $? -le 1; })" \
 && { test -z "$deps" || { echo "unexpected FFmpeg dependencies:"; echo "$deps"; exit 1; }; } \
 && ffmpeg -version | sed -n 1p \
 && ffmpeg -hide_banner -loglevel error -i /opt/ffmpeg/share/probe-h264.mp4 -pix_fmt rgb24 -f rawvideo -y /tmp/probe.raw \
 && test "$(stat -c %s /tmp/probe.raw)" -eq $((8 * 64 * 64 * 3)) \
 && ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=64x64:rate=10 -frames:v 8 -c:v mpeg4 -y /tmp/probe.mp4 \
 && ffmpeg -hide_banner -loglevel error -i /tmp/probe.mp4 -f null - && rm -f /tmp/probe.mp4 /tmp/probe.raw \
 && test -f /usr/lib/x86_64-linux-gnu/libjemalloc.so.2
