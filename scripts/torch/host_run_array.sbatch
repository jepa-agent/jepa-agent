#!/bin/bash
# Bare-host sibling of container_run_array.sbatch, for clusters without
# Apptainer (FFmpeg/OSMesa/jemalloc come from micromamba prefixes on
# LD_LIBRARY_PATH — docs/cluster.md "Running on the host"). One manifest
# line per array task.
#
# Usage:
#   source env.sh
#   export MANIFEST=/path/to/commands.txt        # one full command line per row
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t <walltime> \
#       --array=0-$(( $(wc -l < "$MANIFEST") - 1 ))%16 \
#       --output=outputs/slurm/%x-%A_%a.out -J my_sweep \
#       scripts/torch/host_run_array.sbatch
#
# Notes:
# - Task i runs manifest line i+1. Resubmit failed tasks with --array=3,17,42.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${MANIFEST:?set MANIFEST to the command-manifest path}"
[ -f "$MANIFEST" ] && [ -r "$MANIFEST" ] || { echo "manifest is not a readable file: $MANIFEST" >&2; exit 1; }

cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[ -n "$cmd" ] || { echo "no manifest line for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }

# jemalloc is opt-in (export JOB_LD_PRELOAD=$TS_JEMALLOC before sbatch):
# preloading it under the full torch/CUDA stack segfaults on the gb-west
# GPU nodes, so it is never applied implicitly.
[ -n "${JOB_LD_PRELOAD:-}" ] && export LD_PRELOAD="$JOB_LD_PRELOAD"
echo "job=${SLURM_JOB_ID} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} node=$(hostname) cmd: $cmd"
exec bash -c "$cmd"
