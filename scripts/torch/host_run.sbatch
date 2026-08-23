#!/bin/bash
# Bare-host sibling of container_run.sbatch, for clusters without Singularity
# (FFmpeg/OSMesa/jemalloc come from micromamba prefixes on LD_LIBRARY_PATH —
# docs/cluster.md "Running on the host").
#
# Usage:
#   source env.sh
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t 1-12:00:00 \
#       --output=outputs/slurm/%x-%j.out -J my_job \
#       scripts/torch/host_run.sbatch .venv/bin/python projects/<name>/train.py <overrides...>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
# jemalloc is opt-in (export JOB_LD_PRELOAD=$TS_JEMALLOC before sbatch):
# preloading it under the full torch/CUDA stack segfaults on the gb-west
# GPU nodes, so it is never applied implicitly.
[ -n "${JOB_LD_PRELOAD:-}" ] && export LD_PRELOAD="$JOB_LD_PRELOAD"
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
exec "$@"
