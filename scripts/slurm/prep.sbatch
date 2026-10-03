#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# shellcheck source=scripts/slurm/common.sh
source scripts/slurm/common.sh
check_env
: "${SIF:?}" "${JEPA_IMAGE:?}" "${JEPA_EXPECTED_STAMP:?}"
outside_home "$SIF"
mkdir -p .venv
[[ -f $SIF ]] || mkdir -p "$SIF_DIR"
container_env
export APPTAINER_TMPDIR
APPTAINER_TMPDIR=$(mktemp -d "/tmp/jepa-prep.${SLURM_JOB_ID:?}.XXXXXXXX")
partial=
cleanup() { rm -rf "$APPTAINER_TMPDIR"; [[ -z $partial ]] || rm -f "$partial"; }
trap cleanup EXIT
# Pull only when the image is missing, so a read-only shared SIF_DIR works for
# everyone else; the lock keeps two users from pulling the same image at once.
if [[ ! -f $SIF ]]; then
  (umask 000; touch "$SIF_DIR/$(basename "$SIF").lock")
  (
    umask 022
    flock -x 9
    if [[ ! -f $SIF ]]; then
      partial="$SIF.${SLURM_JOB_ID}.partial"
      trap '[[ -z $partial ]] || rm -f "$partial"' EXIT
      apptainer pull "$partial" "docker://$JEPA_IMAGE"
      mv "$partial" "$SIF"
      partial=
      sha256sum "$SIF" > "$SIF.sha256.${SLURM_JOB_ID}.partial"
      mv "$SIF.sha256.${SLURM_JOB_ID}.partial" "$SIF.sha256"
    fi
  ) 9>>"$SIF_DIR/$(basename "$SIF").lock"
fi
(
  flock -x 8
  [[ $(stamp) = "$JEPA_EXPECTED_STAMP" ]] || fail "lock/config changed since submission; resubmit"
  apptainer exec --home "$APPTAINER_HOME" "$SIF" /usr/local/bin/uv --version ||
    fail "image has no working uv at /usr/local/bin/uv; select an image with uv (no host fallback)"
  if [[ ! -x .venv/bin/python || ! -f .venv/.jepa-sync-stamp || $(cat .venv/.jepa-sync-stamp) != "$JEPA_EXPECTED_STAMP" ]]; then
    read -r -a sync_args <<< "$JEPA_SYNC_ARGS"
    rm -f .venv/.jepa-sync-stamp
    export APPTAINERENV_UV_PROJECT_ENVIRONMENT="$PWD/.venv"
    export APPTAINERENV_UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR"
    export APPTAINERENV_UV_PYTHON_PREFERENCE=only-managed
    # Keep the lock inode when initializing or changing the managed interpreter.
    apptainer exec --home "$APPTAINER_HOME" "$SIF" /usr/local/bin/uv venv --allow-existing .venv
    apptainer exec --home "$APPTAINER_HOME" "$SIF" /usr/local/bin/uv sync --frozen "${sync_args[@]}"
    [[ $(stamp) = "$JEPA_EXPECTED_STAMP" ]] || fail "lock/config changed during sync; resubmit"
    printf '%s\n' "$JEPA_EXPECTED_STAMP" > .venv/.jepa-sync-stamp.partial
    mv .venv/.jepa-sync-stamp.partial .venv/.jepa-sync-stamp
  fi
) 8>.venv/.jepa-sync.lock
