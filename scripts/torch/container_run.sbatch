#!/bin/bash
# Run an arbitrary command inside a Singularity/Apptainer container on a GPU node.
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
: "${SIF:?set SIF to the container image path}"
mkdir -p "${APPTAINER_HOME:?set APPTAINER_HOME (env.sh): the container home, on scratch}"
# the Apptainer directories env.sh names (each only if set); other tools create their own
for d in "${APPTAINER_TMPDIR:-}" "${APPTAINER_CONFIGDIR:-}" "${APPTAINER_CACHEDIR:-}"; do
  if [ -n "$d" ]; then mkdir -p "$d"; fi
done

cd "${SLURM_SUBMIT_DIR:?}"
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
exec singularity exec --nv --home "${APPTAINER_HOME:?set APPTAINER_HOME (env.sh): the container home, on scratch}" "$SIF" "$@"
