#!/usr/bin/env bash
#SBATCH --job-name=pointmaze-ego-data
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
# Submit from the repository root, in a provisioned Python environment.
# Supply the site's CPU partition/account on the sbatch command line.
set -euo pipefail
: "${DATASET_DIR:?Set DATASET_DIR to an absolute cluster dataset directory}"
case "$DATASET_DIR" in
  /*) ;;
  *) echo 'DATASET_DIR must be absolute (Hydra changes working directories).' >&2; exit 1 ;;
esac
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Default collects missing v1 and v2 outputs; VERSIONS=v2 collects r25 only.
for version in ${VERSIONS:-v1 v2}; do
  radius_args=()
  radius_suffix=""
  case "$version" in
    v1) ;;
    v2) radius_args=(--agent-radius 0.25 --ego-cam-back 0.2); radius_suffix="_r25" ;;
    *) echo "Unknown version: $version" >&2; exit 1 ;;
  esac
  for mode in world unicycle; do
    family=""
    if [[ "$mode" == unicycle ]]; then family="_uni"; fi
    for maze in umaze medium; do
      preset="$maze"
      n_landmarks=6
      if [[ "$maze" == umaze ]]; then preset=u_maze; n_landmarks=4; fi
      for style in sparse uniform dense; do
        stem="${DATASET_DIR}/point_maze/${maze}_ego${family}_${style}${radius_suffix}_yolo"
        for seed in 0 42; do
          suffix="_fs5_N1_T5000"
          if [[ "$seed" == 42 ]]; then suffix="_val_fs5_T5000"; fi
          output="${stem}${suffix}"
          if [[ -e "$output" ]]; then
            echo "Skipping existing output: $output"
            continue
          fi
          python scripts/collect_pointmaze.py \
            --maze "$preset" --view egocentric --action-mode "$mode" \
            --wall-style "$style" --wall-seed 0 \
            --ego-fovy 120 --ego-cam-height 0.3 --n-landmarks "$n_landmarks" \
            "${radius_args[@]}" \
            --seed "$seed" --frames 5000 --frameskip 5 --render-size 224 \
            --output "$output"
        done
      done
    done
  done
done
