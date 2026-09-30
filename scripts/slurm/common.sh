#!/bin/bash
# Shared by submit and the batch entry points, from the checkout.
canonical() {
  local path=$1 tail=
  while [[ ! -e $path ]]; do
    tail="/${path##*/}$tail"
    path=${path%/*}
    [[ -n $path ]] || path=/
  done
  path=$(realpath "$path")
  # Resolve dot components in the nonexistent suffix as well.
  local component
  local -a components
  IFS=/ read -r -a components <<< "$tail"
  for component in "${components[@]}"; do
    case "$component" in
      ''|.) ;;
      ..) path=${path%/*};;
      *) path="${path%/}/$component";;
    esac
  done
  printf '%s\n' "${path:-/}"
}
fail() { echo "slurm: $*" >&2; exit 1; }
outside_home() {
  local resolved home
  [[ $1 = /* ]] || fail "use an absolute path: $1"
  resolved=$(canonical "$1")
  home=$(canonical "${HOME:?}")
  case "$resolved" in "$home"|"$home"/*) fail "path under \$HOME: $1";; esac
}
check_env() {
  local name
  outside_home "$PWD"
  outside_home "$PWD/.venv"
  for name in SIF_DIR APPTAINER_HOME APPTAINER_CACHEDIR APPTAINER_CONFIGDIR UV_PYTHON_INSTALL_DIR; do
    [[ -n ${!name:-} ]] || fail "source env.sh: set $name on scratch"
    outside_home "${!name}"
  done
  [[ -f uv.lock && -f pyproject.toml ]] || fail "run from the checkout root"
  export JEPA_SYNC_ARGS=${JEPA_SYNC_ARGS-'--all-extras --no-extra envs-rope'}
}
stamp() {
  local -a args
  read -r -a args <<< "$JEPA_SYNC_ARGS"
  {
    sha256sum < uv.lock
    sha256sum < pyproject.toml
    printf '%s\0' --frozen "${args[@]}"
  } | sha256sum | cut -d ' ' -f 1
}
check_stamp() {
  [[ $(stamp) = "${JEPA_EXPECTED_STAMP:?submit this job with scripts/slurm/submit}" &&
     -f .venv/.jepa-sync-stamp &&
     $(cat .venv/.jepa-sync-stamp) = "$JEPA_EXPECTED_STAMP" ]] ||
    fail "venv stamp changed or missing; resubmit with scripts/slurm/submit"
}
container_env() {
  mkdir -p "$APPTAINER_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_CONFIGDIR"
  export APPTAINERENV_PREPEND_PATH="$PWD/.venv/bin"
  export APPTAINERENV_VIRTUAL_ENV="$PWD/.venv"
}
