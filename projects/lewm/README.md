# LeWorldModel (LeWM)

LeWM trains a JEPA end-to-end from pixels with two loss terms. One is next-latent
prediction, and the other is SIGReg, which keeps the latents isotropic Gaussian. This
project reimplements LeWM on the package's contracts, trains it on our data and plans
with it. The results against DINO-WM are in [reproduction.md](reproduction.md).

The paper is Maes, Le Lidec, Scieur, LeCun, Balestriero, *LeWorldModel: Stable
End-to-End Joint-Embedding Predictive Architecture from Pixels*,
[arXiv:2603.19312](https://arxiv.org/abs/2603.19312), and its reference code is [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT).

## Components

Each part of LeWM maps to a component or config here.

| LeWM | here |
|---|---|
| ViT-tiny (patch 14, 224 px) from scratch, CLS token, BatchNorm projector | `ViTEncoder` (`model/encoder=vit_tiny`) |
| action embedder over the 5 frameskip actions | `ActionEmbedder` |
| causal AdaLN-zero predictor over 3 frames + BatchNorm output MLP | `AdaLNPredictor` (`model/predictor=adaln`) |
| MSE to the next latent (target not detached) + 0.09 · SIGReg per frame | `pred_mse` (`target: online`) + `sigreg` (`per_frame: true`, 1024 slices), the SIGReg term from #49 |
| AdamW 5e-5, wd 1e-3, warmup-cosine, grad clip 1, batch 128, bf16, 10 epochs | `training=lewm` |

## Setup

```bash
uv sync --all-extras --no-extra envs-rope
export DATASET_DIR=/path/to/data   # pusht_noise/, wall_single/, point_maze/
```

On SLURM, run `source env.sh` and wrap the commands with `bin/ja submit --`, as
described in [docs/cluster.md](../../docs/cluster.md).

## Training

```bash
python projects/lewm/train.py                                   # PushT
python projects/lewm/train.py env=tworoom dataset=tworoom
python projects/lewm/train.py env=point_maze dataset=point_maze
```

## Planning

The first three configs run our planning protocols, and the comments give the v0.1
settings for PushT and for the other envs. `plan_lewm_cem` runs LeWM's own CEM
settings.

```bash
# our protocols, with the v0.1 PushT settings (objective.alpha=1 open-loop,
# objective=staged for MPC); other envs: env=<env> dataset=<env>, and
# objective=all for plan_mpc
python projects/lewm/plan.py --config-name=plan_gd  ckpt_path=<run>/checkpoints/model_latest.pt
python projects/lewm/plan.py --config-name=plan_cem ckpt_path=...
python projects/lewm/plan.py --config-name=plan_mpc ckpt_path=...
# LeWM's own settings: CEM 300 samples x 30 iterations, 2 plans of 25 env steps
python projects/lewm/plan.py --config-name=plan_lewm_cem ckpt_path=...
```
