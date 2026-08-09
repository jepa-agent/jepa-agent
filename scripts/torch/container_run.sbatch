#!/bin/bash
# Run an arbitrary command inside a Singularity/Apptainer container on a GPU node.
#
# Usage (all cluster-/user-specific values are flags or env vars — never commit paths):
#   export SIF=/path/to/image.sif
#   export SINGULARITYENV_LD_LIBRARY_PATH=/path/to/extra/libs   # optional (e.g. FFmpeg)
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t 1-12:00:00 \
#       --output=outputs/slurm/%x-%j.out -J my_job \
#       scripts/torch/container_run.sbatch uv run python projects/<name>/train.py <overrides...>
#
# Notes:
# - The submission environment propagates into the job (SLURM default) and into
#   the container (Apptainer default); use SINGULARITYENV_* for variables the
#   container runtime would otherwise scrub (LD_LIBRARY_PATH).
# - The command runs from the submission directory (SLURM_SUBMIT_DIR).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

set -euo pipefail
: "${SIF:?set SIF to the container image path}"

cd "${SLURM_SUBMIT_DIR:?}"
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
exec singularity exec --nv "$SIF" "$@"
