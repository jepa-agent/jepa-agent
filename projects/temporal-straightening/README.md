# Temporal Straightening for Latent Planning

This project holds the entry points and configs for the temporal-straightening paper.
The method adds a curvature term on latent trajectories,
`jepa_agent.models.objectives.Curv`. It makes Euclidean distance a better proxy for
geodesic distance and stabilizes gradient-based planning. The logic lives in the
`jepa_agent` package, and this directory only composes configs and calls into it. The
reproduction of the paper's Table 1 is in [reproduction.md](reproduction.md).

## Setup

```bash
# envs-metaworld and envs-isaaclab cannot coexist (mujoco pins); drop either.
# This project needs neither, so it matches CI's test environment.
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/data   # point_maze/, point_maze_medium/, wall_single/, pusht_noise/
# headless mujoco rendering:
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
```

On SLURM, run `source env.sh`, which sets the mujoco variables. Then wrap any command
below with `bin/ja submit --`, as described in [docs/cluster.md](../../docs/cluster.md).

## Training

The paper's two arms differ by one config name.

```bash
# baseline: stop-grad only, no straightening
uv run python projects/temporal-straightening/train.py env=point_maze dataset=point_maze

# paper method: curvature regularization at 1e-1
uv run python projects/temporal-straightening/train.py --config-name=straighten
```

Each encoder variant uses the curvature mode the paper gives it.

- Global-feature encoders take curvature per token, the paper's `cos` mode.
- Patch encoders take it on an MLP pooling head, the paper's `aggcos` mode. The
  `curv_pooled` recipe registers that head and names it in the curvature term in
  one place.

```bash
# global-feature encoders use per-token curvature (legacy mode=cos)
... --config-name=straighten model/encoder=dino_global
... --config-name=straighten model/encoder=small_resnet

# patch encoders take curvature on an MLP pooling head (legacy aggcos); the
# curv_pooled recipe registers the head and names it in the term in one place
... --config-name=straighten model/encoder=dino_channel +model/loss=curv_pooled
... --config-name=straighten model/encoder=resnet_spatial +model/loss=curv_pooled
```

The task suite is `env=point_maze|point_maze_medium|tworoom|pusht`, each with the
matching `dataset=` group, and it does not include the paper's deformable envs.

### Decoder probe

The arms train without a decoder, but decoded rollouts (`decode_for_viz=true`) and the open-loop image metrics need one. To add it, fit a VQ-VAE head on a trained
checkpoint's frozen latents with the shared probe, `jepa_agent.training.train_decoder`.

```bash
python projects/temporal-straightening/train_decoder.py \
    ckpt_path=<run>/checkpoints/model_latest.pt env=<name> dataset=<name>
```

The head is stored with `trainable: false`, so the output checkpoint plans exactly
like its base checkpoint.

## Planning

Three protocols match the paper's eval configs. They are open-loop GD, open-loop CEM
and closed-loop MPC with GD.

```bash
# open-loop GD / open-loop CEM / closed-loop MPC+GD
uv run python projects/temporal-straightening/plan.py --config-name=plan_gd \
    ckpt_path=/path/checkpoints/model_latest.pt
uv run python projects/temporal-straightening/plan.py --config-name=plan_cem ckpt_path=...
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc ckpt_path=...

# other envs
... env=point_maze_medium dataset=point_maze_medium
... env=tworoom dataset=tworoom
```

The point mazes and tworoom have no gymnasium interface, so they vectorize in-process (`env.sync_only`), while PushT runs on subprocess workers.
