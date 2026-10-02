#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${MANIFEST:?}" "${SLURM_ARRAY_TASK_ID:?}"
[[ $SLURM_ARRAY_TASK_ID =~ ^[0-9]+$ ]] || exit 1
cmd=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[[ -n $cmd ]] || { echo "no command for task $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
exec bash scripts/slurm/run.sbatch bash -c "$cmd"
