#!/usr/bin/env bash
#SBATCH --job-name=pointmaze-ego-data
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# Collect the egocentric PointMaze driving collections and pack each into a
# LeRobot v3.0 root, $DATASET_DIR/point_maze_ego_<maze>_unique, with one
# training trajectory (seed 0: 5k frames on U-maze, 20k on Medium) and one
# 5k-frame validation trajectory (seed 42). These settings follow
# the paper's first-person maze protocol. Rendering needs EGL (or OSMesa).
# Submit from the repository root, in a provisioned Python environment; supply
# the site's partition/account on the sbatch command line. MAZES selects mazes;
# KEEP_RAW=1 keeps the raw tensor collections next to each root.
set -euo pipefail
: "${DATASET_DIR:?Set DATASET_DIR to an absolute dataset directory}"
case "$DATASET_DIR" in
  /*) ;;
  *) echo 'DATASET_DIR must be absolute (Hydra changes working directories).' >&2; exit 1 ;;
esac
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DRIVE='{"thrust_ar": 0.6, "turn_ar": 0.5, "thrust_noise": 0.5, "turn_noise": 0.6}'
for maze in ${MAZES:-umaze medium}; do
  case "$maze" in
    umaze) preset=u_maze; train_frames=5000 ;;
    medium) preset=medium; train_frames=20000 ;;
    *) echo "unknown maze: $maze" >&2; exit 1 ;;
  esac
  out="${DATASET_DIR}/point_maze_ego_${maze}_unique"
  if [[ -e "$out" ]]; then
    echo "Skipping existing output: $out"
    continue
  fi
  raw="${out}.raw"
  for split in train val; do
    seed=0 frames=$train_frames
    if [[ "$split" == val ]]; then seed=42 frames=5000; fi
    # the collector writes manifest.json last: without it the collection is incomplete
    [[ -e "$raw/$split/manifest.json" ]] && continue
    rm -rf "${raw:?}/$split"
    python -m jepa_agent.data.envs.point_maze_ego.collect \
      --maze "$preset" --view egocentric --wall-style unique --wall-seed 0 \
      --maze-scale 2.0 --exploration drive --escape --drive-config "$DRIVE" \
      --agent-radius 0.25 --ego-cam-back 0.10 \
      --seed "$seed" --frames "$frames" --frameskip 5 --render-size 224 \
      --output "$raw/$split"
  done
  python -m jepa_agent.data.envs.point_maze_ego pack --train "$raw/train" --val "$raw/val" --out "$out"
  if [[ "${KEEP_RAW:-0}" != 1 ]]; then rm -rf "$raw"; fi
done
