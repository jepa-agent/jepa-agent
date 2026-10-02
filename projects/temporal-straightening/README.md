# Temporal Straightening for Latent Planning

Entry points and configs for the temporal-straightening paper: a curvature
term on latent trajectories (`jepa_agent.models.objectives.Curv`) that makes
Euclidean distance a better proxy for geodesic distance and stabilizes
gradient-based planning. All logic lives in the `jepa_agent` package; this
directory only composes configs and calls into it.

## Setup

```bash
# envs-metaworld and envs-rope cannot coexist (mujoco pins); drop either.
# This project needs neither, so it matches CI's test environment.
uv sync --all-extras --no-extra envs-rope
export DATASET_DIR=/path/to/data   # point_maze/, point_maze_medium/, wall_single/, pusht_noise/
# headless mujoco rendering:
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
```

On SLURM, `source env.sh` (includes the mujoco variables) and wrap any command
below with `scripts/torch/container_run.sbatch` ([docs/cluster.md](../../docs/cluster.md)).

## Training

The two arms of the paper differ by one config name:

```bash
# baseline: stop-grad only, no straightening
uv run python projects/temporal-straightening/train.py env=point_maze dataset=point_maze

# paper method: curvature regularization at 1e-1
uv run python projects/temporal-straightening/train.py --config-name=straighten
```

Encoder variants map to curvature modes as in the paper:

```bash
# global-feature encoders use per-token curvature (legacy mode=cos)
... --config-name=straighten model/encoder=dino_global
... --config-name=straighten model/encoder=small_resnet

# patch encoders take curvature on an MLP pooling head (legacy aggcos); the
# curv_pooled recipe registers the head and names it in the term in one place
... --config-name=straighten model/encoder=dino_channel +model/loss=curv_pooled
... --config-name=straighten model/encoder=resnet_spatial +model/loss=curv_pooled
```

Task suite: `env=point_maze|point_maze_medium|tworoom|pusht` with the matching
`dataset=` group (all four ported; the deformable envs were not).

## Planning

Three protocols, matching the paper's eval configs:

```bash
# open-loop GD / open-loop CEM / closed-loop MPC+GD
uv run python projects/temporal-straightening/plan.py --config-name=plan_gd \
    ckpt_path=/path/checkpoints/model_final.pt
uv run python projects/temporal-straightening/plan.py --config-name=plan_cem ckpt_path=...
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc ckpt_path=...

# other envs
... env=point_maze_medium dataset=point_maze_medium
... env=tworoom dataset=tworoom
```

The point mazes and tworoom have no gymnasium surface, so they vectorize
in-process (`env.sync_only`); PushT runs on subprocess workers.
