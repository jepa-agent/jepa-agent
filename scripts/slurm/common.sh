#!/bin/bash
# Shared by submit, bin/ja's doctor and the batch entry points, from the checkout.
canonical() {
  local path=$1 tail=
  while [[ ! -e $path ]]; do
    tail="/${path##*/}$tail"
    path=${path%/*}
    [[ -n $path ]] || path=/
  done
  path=$(realpath "$path")
  # Resolve dot components in the nonexistent suffix as well. The loop needs a
  # suffix: an empty array is unbound under set -u in bash 3.2.
  if [[ -n $tail ]]; then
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
  fi
  printf '%s\n' "${path:-/}"
}
fail() { echo "slurm: $*" >&2; exit 1; }
# One image contract: how the pinned reference is read and where its SIF lives.
IMAGE_RE='^[A-Za-z0-9][A-Za-z0-9.:-]*/[A-Za-z0-9_./-]+(:[A-Za-z0-9_.-]+)?@sha256:[a-fA-F0-9]{64}$'
# Print the reference pinned in containers/IMAGE; nonzero when the file is
# missing or holds anything but one valid pinned reference.
pinned_image() {
  local ref=
  if [[ -f containers/IMAGE ]]; then
    ref=$(sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' containers/IMAGE)
  fi
  if [[ -n $ref && $ref =~ $IMAGE_RE ]]; then
    printf '%s\n' "$ref"
  else
    return 1
  fi
}
# Print the SIF file for the pinned reference $1: $SIF when set, else the
# $SIF_DIR/<name>@sha256-<digest>.sif the first submit pulls.
sif_path() {
  local name=${1%@sha256:*}
  name=${name##*/}
  name=${name%%:*}
  printf '%s\n' "${SIF:-${SIF_DIR:?}/$name@sha256-${1##*:}.sif}"
}
# Optional storage paths from env.sh: checked against $HOME and bound into the container.
STORAGE_VARS=(CACHE_ROOT UV_CACHE_DIR HF_HOME TORCH_HOME TRITON_CACHE_DIR
  TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH XDG_CACHE_HOME MPLCONFIGDIR MAMBA_ROOT_PREFIX
  WANDB_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR WANDB_DATA_DIR DATASET_DIR BENCH_DIR
  JEPA_ARTIFACTS)
# Required in the environment (env.sh) before any launcher runs.
REQUIRED_VARS=(SIF_DIR APPTAINER_HOME APPTAINER_CACHEDIR APPTAINER_CONFIGDIR UV_PYTHON_INSTALL_DIR)
# The venv sync arguments every prep job uses; env.sh may override them (JEPA_SYNC_ARGS).
DEFAULT_SYNC_ARGS='--all-extras --no-extra envs-isaaclab'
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
  for name in "${REQUIRED_VARS[@]}"; do
    [[ -n ${!name:-} ]] || fail "source env.sh: set $name on scratch"
    outside_home "${!name}"
  done
  for name in "${STORAGE_VARS[@]}"; do
    [[ -z ${!name:-} ]] || outside_home "${!name}"
  done
  [[ -f uv.lock && -f pyproject.toml ]] || fail "run from the checkout root"
  export JEPA_SYNC_ARGS=${JEPA_SYNC_ARGS-$DEFAULT_SYNC_ARGS}
}
stamp() {
  local -a args
  read -r -a args <<< "${JEPA_SYNC_ARGS-$DEFAULT_SYNC_ARGS}"
  {
    sha256sum < uv.lock
    sha256sum < pyproject.toml
    if [[ -f .python-version ]]; then sha256sum < .python-version; fi
    printf '%s\0' --frozen "${args[@]}"
  } | sha256sum | cut -d ' ' -f 1
}
check_stamp() {
  [[ $(stamp) = "${JEPA_EXPECTED_STAMP:?submit this job with scripts/slurm/submit}" &&
     -x .venv/bin/python && -f .venv/.jepa-sync-stamp &&
     $(cat .venv/.jepa-sync-stamp) = "$JEPA_EXPECTED_STAMP" ]] ||
    fail "venv stamp changed or missing; resubmit with scripts/slurm/submit"
}
container_env() {
  mkdir -p "$APPTAINER_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_CONFIGDIR"
  local name path source checkout bind dest
  local -a binds entries dests user_dests
  checkout=$(realpath "$PWD")
  binds=() dests=() user_dests=()
  IFS=, read -r -a entries <<< "${APPTAINER_BIND:-}"
  # Destinations already bound by the user; configured paths matching one are skipped.
  for bind in "${entries[@]}"; do
    [[ -n $bind ]] || continue
    dest=${bind#*:}; dest=${dest%%:*}
    [[ $bind = *:* ]] || dest=$bind
    user_dests+=("$dest")
  done
  for name in UV_PYTHON_INSTALL_DIR SIF_DIR "${STORAGE_VARS[@]}" PWD; do
    path=${!name:-}
    [[ -n $path ]] || continue
    [[ $path != *:* ]] || fail "$name contains ':', which APPTAINER_BIND cannot carry: $path"
    # A destination the user already binds is covered by that entry.
    for dest in "${user_dests[@]}"; do
      [[ $dest != "$path" ]] || continue 2
    done
    [[ -d $path ]] || mkdir -p "$path" 2>/dev/null || fail "cannot create $name=$path"
    source=$(realpath "$path")
    [[ $source != *:* ]] || fail "$name resolves to a path with ':', which APPTAINER_BIND cannot carry: $source"
    # A path inside the checkout is already visible through the checkout's bind.
    if [[ $name != PWD ]]; then
      case "$path" in "$PWD"|"$PWD"/*|"$checkout"|"$checkout"/*)
        case "$source" in "$PWD"|"$PWD"/*|"$checkout"|"$checkout"/*)
          continue
          ;;
        esac
        # Symlink out of the checkout: bind the resolved target at its own location.
        entries+=("$source")
        continue
        ;;
      esac
    fi
    # The job uses the configured path; bind the resolved directory there.
    if [[ $source = "$path" ]]; then entries+=("$path"); else entries+=("$source:$path"); fi
  done
  # One bind per container destination; the first (the user's APPTAINER_BIND) wins.
  for bind in "${entries[@]}"; do
    [[ -n $bind ]] || continue
    dest=${bind#*:}; dest=${dest%%:*}
    [[ $bind = *:* ]] || dest=$bind
    for existing in "${dests[@]}"; do
      [[ $existing != "$dest" ]] || continue 2
    done
    binds+=("$bind") dests+=("$dest")
  done
  APPTAINER_BIND=$(IFS=,; printf '%s' "${binds[*]}")
  export APPTAINER_BIND
  export APPTAINERENV_PREPEND_PATH="$PWD/.venv/bin"
  export APPTAINERENV_VIRTUAL_ENV="$PWD/.venv"
}
