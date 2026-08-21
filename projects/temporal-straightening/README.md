# Temporal Straightening for Latent Planning

Entry points and configs for the temporal-straightening paper: a curvature
regularizer on latent trajectories (`jepa_agent.training.losses.Curvature`) that makes
Euclidean distance a better proxy for geodesic distance and stabilizes
gradient-based planning. All logic lives in the `jepa_agent` package; this
directory only composes configs and calls into it.

## Setup

```bash
uv sync --all-extras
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
# global-feature encoders use patch-free curvature (mode=cos)
... --config-name=straighten model/encoder=dino_global
... --config-name=straighten model/encoder=small_resnet

# patch encoders with a pooling head use pooled curvature (mode=aggcos)
... --config-name=straighten model/encoder=dino_channel \
    model.regularizers.curvature.mode=aggcos
... --config-name=straighten model/encoder=resnet_spatial \
    model.regularizers.curvature.mode=aggcos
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

# distribution shifts at the env boundary
... 'shift.layout={maze_spec: "${...}"}'            # point maze: swap the maze
... 'shift.dynamics={damping_scale: 2.0}'           # point maze: heavier dynamics
... 'shift.layout={wall_location: 40, door_location: 20}'  # tworoom: move the wall
```

The point mazes and tworoom have no gymnasium surface, so they vectorize
in-process (`env.sync_only`); PushT runs on subprocess workers.
