#!/bin/bash
# Bare-host sibling of run.sbatch, for clusters without Apptainer
# (FFmpeg/OSMesa/jemalloc come from micromamba prefixes on LD_LIBRARY_PATH —
# docs/cluster.md).
#
# Usage:
#   source env.sh
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t 1-12:00:00 \
#       --output=outputs/slurm/%x-%j.out -J my_job \
#       scripts/slurm/host_run.sbatch .venv/bin/python projects/<name>/train.py <overrides...>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
# jemalloc is opt-in (export JOB_LD_PRELOAD=/path/to/libjemalloc.so.2 before sbatch):
# Set it only after validating compatibility with the host CUDA stack.
[ -n "${JOB_LD_PRELOAD:-}" ] && export LD_PRELOAD="$JOB_LD_PRELOAD"
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
exec "$@"
