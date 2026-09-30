# containers

`Dockerfile` is the recipe for the image cluster jobs run in: the OS layer only
(CUDA/cuDNN, a minimal FFmpeg 7 built from source, OSMesa/EGL, jemalloc), no
Python environment. The OCI
image is the artifact. The `build-image` workflow builds one per CUDA variant on
every change to this directory and on manual dispatch, checks each under Docker
and, derived into a SIF, under Apptainer, and publishes it as
`ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>`. Only a run on main
publishes: a pull request, or a manual dispatch from any other branch, builds
and checks without pushing tags; what is pushed is the image the checks ran on.

The image is public; no login is needed to pull it.

```bash
# Apptainer (clusters): derive the SIF once, keep one shared copy
apptainer pull jepa-agent-base_cuda13.0.sif \
    docker://ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0
# Docker (workstations, cloud queues)
docker pull ghcr.io/agentic-learning-ai-lab/jepa-agent-base:cuda13.0
```

For a run you want to reproduce, pull by the digest the publish job prints
(`...jepa-agent-base@sha256:<digest>`) instead of the tag, since tags move with
each build. The image holds no Python: jobs run a jepa-agent checkout's `.venv`
inside it. `docs/cluster.md` ("The image") covers the variants and the cluster
setup.

`fixtures/probe-h264.mp4` is a 1.8 KB H.264 clip (8 frames, 64x64, encoded with
the test suite's encoder) that the image's build-time check and the CI smoke
decode through swscale, since the minimal FFmpeg cannot encode H.264 itself.
