#!/bin/bash
# Run an arbitrary command inside an Apptainer container on a GPU node.
#
# Usage (all cluster-/user-specific values are env vars — never commit paths;
# source an env.sh created from scripts/torch/env.example.sh, see docs/cluster.md):
#   source env.sh
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t 1-12:00:00 \
#       --output=outputs/slurm/%x-%j.out -J my_job \
#       scripts/torch/container_run.sbatch .venv/bin/python projects/<name>/train.py <overrides...>
#
# Notes:
# - The submission environment propagates into the job (SLURM default) and into
#   the container (Apptainer default); use SINGULARITYENV_* for variables the
#   container runtime would otherwise scrub (LD_PRELOAD, LD_LIBRARY_PATH).
# - The command runs from the submission directory (SLURM_SUBMIT_DIR).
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
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
exec apptainer exec --nv --home "${APPTAINER_HOME:?set APPTAINER_HOME (env.sh): the container home, on scratch}" "$SIF" "$@"
