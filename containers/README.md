# containers

`Dockerfile` is the recipe for the image cluster jobs run in: the OS layer only
(CUDA/cuDNN, a minimal FFmpeg 7 built from source, OSMesa/EGL, jemalloc), no
Python environment. The OCI
image is the artifact. The `build-image` workflow builds one per CUDA variant on
every change to this directory and on manual dispatch, checks each under Docker
and, derived into a SIF, under Apptainer, and publishes it as
`ghcr.io/agentic-learning-ai-lab/jepa-agent-base:<variant>`. A pull request that
touches the recipe builds and checks without publishing.

Clusters pull the SIF from that image (`apptainer pull docker://...`) and keep
one shared copy; Docker users run the image as is. `docs/cluster.md` ("The
image") says how.
