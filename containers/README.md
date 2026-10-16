# containers

`Dockerfile` is the recipe for the image that cluster jobs run in. The image
holds only the OS layer: CUDA and cuDNN, a minimal FFmpeg 7 built from source,
OSMesa and EGL, and jemalloc. It has no Python environment, because jobs run a
checkout's `.venv` inside it, and the published artifact is the OCI image.

## Image builds

The `build-image` workflow builds one image per CUDA variant on every change to
this directory and on manual dispatch. It checks each image under Docker and,
after deriving a SIF from it, under Apptainer. Then it publishes the image as
`ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>`.

Only a run on `main` publishes, while a pull request or a manual dispatch from
any other branch builds and checks the image without pushing tags. The image that
is pushed is the one the checks ran on.

## Pulling the image

For cluster jobs, `scripts/slurm/submit` pulls the image pinned in
`containers/IMAGE`, and for other workflows you pull it yourself. The image is
public, so you don't need to log in:

```bash
# Apptainer (other workflows): derive a SIF
apptainer pull jepa-agent-base_cuda13.0.sif \
    docker://ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0
# Docker (workstations, cloud queues)
docker pull ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0
```

Tags are overwritten on every rebuild, so to reproduce a run, pull the digest
that the publish job prints, `...jepa-agent-base@sha256:<digest>`. The "Container
image" section of `docs/cluster.md` covers the variants and the driver each one
needs.

## Test fixture

`fixtures/probe-h264.mp4` is a 1.8 KB H.264 clip of 8 frames at 64x64, encoded
with the test suite's encoder. The minimal FFmpeg cannot encode H.264 itself, so
the image's build-time check and the CI smoke test decode this clip through
swscale.
