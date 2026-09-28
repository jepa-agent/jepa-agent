# containers

`jepa-agent-base.def` is the Apptainer recipe for the image cluster jobs run in:
the OS layer only (CUDA/cuDNN, FFmpeg 7, OSMesa/EGL, jemalloc), no Python
environment. The `build-image` workflow builds one SIF per CUDA variant on
every change to this directory and on manual dispatch, and publishes them with
checksums to
[huggingface.co/agentic-learning-ai-lab/jepa-agent-images](https://huggingface.co/agentic-learning-ai-lab/jepa-agent-images).
A pull request that touches the recipe builds without publishing.
`docs/cluster.md` ("The image") says how to fetch and use one.
