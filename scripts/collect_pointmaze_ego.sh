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
for maze in umaze medium; do
  preset="$maze"
  if [[ "$maze" == umaze ]]; then preset=u_maze; fi
  for style in ${WALL_STYLES:-sparse}; do
    stem="${DATASET_DIR}/point_maze/${maze}_ego_${style}_driving_v1"
    for seed in 0 42; do
      suffix="_fs5_N1_T5000"
      if [[ "$seed" == 42 ]]; then suffix="_val_fs5_T5000"; fi
      output="${stem}${suffix}"
      if [[ -e "$output" ]]; then
        echo "Skipping existing output: $output"
        continue
      fi
      python scripts/collect_pointmaze.py \
        --maze "$preset" --view egocentric --action-mode unicycle \
        --maze-scale 2 --agent-radius 0.25 --ego-cam-back 0.10 \
        --no-forward-only --motor-gear 200 --damping-scale 20 --max-speed 10 \
        --wall-friction 1 --lateral-damping 1 --exploration drive \
        --wall-style "$style" --wall-seed 0 \
        --seed "$seed" --frames 5000 --frameskip 5 --render-size 224 \
        --output "$output"
    done
  done
done
