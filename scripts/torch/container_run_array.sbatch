#!/bin/bash
# Run one line of a command manifest per array task inside an Apptainer
# container on a GPU node. Array sibling of container_run.sbatch —
# use it to launch N similar jobs (eval sweeps, per-shard processing) with a
# single sbatch call instead of N submissions.
#
# Usage (all cluster-/user-specific values are env vars — never commit paths;
# source an env.sh created from scripts/torch/env.example.sh, see docs/cluster.md):
#   source env.sh
#   export MANIFEST=/path/to/commands.txt        # one full command line per row
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t <walltime> \
#       --array=0-$(( $(wc -l < "$MANIFEST") - 1 ))%16 \
#       --output=outputs/slurm/%x-%A_%a.out -J my_sweep \
#       scripts/torch/container_run_array.sbatch
#
# Notes:
# - Task i runs manifest line i+1. Resubmit failed tasks with --array=3,17,42.
# - All tasks share the job's walltime/resources; group commands with similar
#   cost into one manifest and submit heavier groups as a separate array.
# - The submission environment propagates into the job (SLURM default) and the
#   container (Apptainer default); use SINGULARITYENV_* for variables the
#   container runtime scrubs (LD_LIBRARY_PATH, LD_PRELOAD).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SIF:?set SIF to the container image path}"
case "${SLURM_SUBMIT_DIR:?}" in "${HOME:-/nonexistent}" | "${HOME:-/nonexistent}"/*)
  echo "submit from a checkout on scratch: \$HOME is not mounted in the container (--home)" >&2; exit 1;;
esac
: "${MANIFEST:?set MANIFEST to the command-manifest path}"
[ -f "$MANIFEST" ] && [ -r "$MANIFEST" ] || { echo "manifest is not a readable file: $MANIFEST" >&2; exit 1; }
# the Apptainer directories env.sh names, all required and all on scratch: an unset
# one sends Apptainer back to $HOME, and one placed under $HOME fills it
for d in "${APPTAINER_HOME:?set APPTAINER_HOME (env.sh): the container home, on scratch}" \
  "${APPTAINER_TMPDIR:?set APPTAINER_TMPDIR (env.sh): on scratch}" \
  "${APPTAINER_CACHEDIR:?set APPTAINER_CACHEDIR (env.sh): on scratch}" \
  "${APPTAINER_CONFIGDIR:?set APPTAINER_CONFIGDIR (env.sh): on scratch}"; do
  case "$d" in "${HOME:-/nonexistent}" | "${HOME:-/nonexistent}"/*)
    echo "Apptainer directory under \$HOME: $d (env.sh puts them on scratch)" >&2; exit 1;;
  esac
  mkdir -p "$d"
done

cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[ -n "$cmd" ] || { echo "no manifest line for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }
echo "job=${SLURM_JOB_ID} array=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) cmd: $cmd"
exec apptainer exec --nv --home "${APPTAINER_HOME:?set APPTAINER_HOME (env.sh): the container home, on scratch}" "$SIF" bash -c "$cmd"
