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

Clusters pull the SIF from that image (`apptainer pull docker://...`) and keep
one shared copy; Docker users run the image as is. `docs/cluster.md` ("The
image") says how.

`fixtures/probe-h264.mp4` is a 1.8 KB H.264 clip (8 frames, 64x64, encoded with
the test suite's encoder) that the image's build-time check and the CI smoke
decode through swscale, since the minimal FFmpeg cannot encode H.264 itself.
