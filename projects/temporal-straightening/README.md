# Temporal Straightening for Latent Planning

This project trains and evaluates the world models of the temporal-straightening
paper. The method adds a curvature loss on latent trajectories, which makes
Euclidean distance a better proxy for geodesic distance and stabilizes
gradient-based planning. The loss and models live in the `jepa_agent` package,
and this directory holds only the entry points and configs. The reproduction of
the paper's Table 1 and further results are in [reproduction.md](reproduction.md).

## Setup

```bash
# envs-metaworld and envs-isaaclab conflict (MuJoCo pins); this project needs neither
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/data   # wall_single/, point_maze/, point_maze_medium/, pusht_noise/
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa   # headless rendering
```

On Slurm, `source env.sh` sets the rendering variables. Wrap any command below
in `bin/ja submit --`, as described in [docs/cluster.md](../../docs/cluster.md).

## Training

The paper's two arms differ by one config name. The default `train` config is
the baseline, with stop-gradient targets and no straightening, and `straighten`
adds the curvature loss at weight 0.1.

```bash
# baseline
uv run python projects/temporal-straightening/train.py env=point_maze dataset=point_maze

# paper method: curvature loss at weight 0.1
uv run python projects/temporal-straightening/train.py --config-name=straighten
```

The curvature mode depends on the encoder. Global-feature encoders take
curvature per token, the paper's `cos` mode. Patch encoders take it on an MLP
pooling head, the paper's `aggcos` mode, which you add with
`+model/loss=curv_pooled`.

```python
# cos_curvature and Curv.forward in jepa_agent/models/objectives/curvature.py,
# without the mask that skips near-stationary steps
def cos_curvature(features):                       # (b, T, ..., d) latents of a window
    v1 = features[:, 1:-1] - features[:, :-2]      # the step into each middle frame
    v2 = features[:, 2:] - features[:, 1:-1]       # the step out of it
    return (1.0 - F.cosine_similarity(v1, v2, dim=-1)).mean()

def forward(self, ctx):
    if self.head is None:                          # per token (cos)
        return cos_curvature(ctx.z_split[Modality.VISUAL])
    return cos_curvature(ctx.heads[self.head](ctx.z_split))   # pooling head (aggcos)
```

```bash
# global-feature encoders: per-token curvature (cos)
... --config-name=straighten model/encoder=dino_global
... --config-name=straighten model/encoder=small_resnet

# patch encoders: curvature on an MLP pooling head (aggcos)
... --config-name=straighten model/encoder=dino_channel +model/loss=curv_pooled
... --config-name=straighten model/encoder=resnet_spatial +model/loss=curv_pooled
```

Pick the task with `env=point_maze|point_maze_medium|tworoom|pusht` and the
matching `dataset=`. The paper's deformable environments are not included.

### Decoder probe

The `train` and `straighten` arms fit a VQ-VAE decoder on detached latents, and
the ManiSkill and OGBench configs train without one. To decode rollouts
(`decode_for_viz=true`) or compute the open-loop image metrics for a checkpoint
without a decoder, fit one on its frozen latents:

```bash
uv run python projects/temporal-straightening/train_decoder.py \
    ckpt_path=/abs/path/to/run/checkpoints/model_latest.pt env=<name> dataset=<name>
```

The new decoder is not trainable, so the output checkpoint plans exactly like
the one it came from.

## Planning

Three configs match the paper's evaluation protocols: open-loop GD
(`plan_gd`), open-loop CEM (`plan_cem`) and closed-loop MPC with GD
(`plan_mpc`). Give `ckpt_path` as an absolute path, because the planner runs in
its own output directory.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_gd \
    ckpt_path=/abs/path/to/run/checkpoints/model_latest.pt
uv run python projects/temporal-straightening/plan.py --config-name=plan_cem ckpt_path=...
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc ckpt_path=...

# other envs
... env=point_maze_medium dataset=point_maze_medium
... env=tworoom dataset=tworoom
```
