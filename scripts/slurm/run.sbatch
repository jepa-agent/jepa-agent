#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# shellcheck source=scripts/slurm/common.sh
source scripts/slurm/common.sh
check_env
: "${SIF:?}"
outside_home "$SIF"
# Keep prep from mutating this environment while it is in use.
check_stamp
# read-write: a shared lock on NFS needs a readable descriptor (EBADF otherwise)
exec 8<>.venv/.jepa-sync.lock
flock -s 8
check_stamp
container_env
nv=()
case "${CUDA_VISIBLE_DEVICES:-}" in
  ''|-1|NoDevFiles|void) ;;
  *) nv=(--nv);;
esac
if [[ ${SLURM_GPUS_ON_NODE:-0} != 0 ]]; then nv=(--nv); fi
echo "job=${SLURM_JOB_ID} node=$(hostname) cmd: $*"
apptainer exec "${nv[@]}" --home "$APPTAINER_HOME" "$SIF" "$@"
