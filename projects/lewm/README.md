# LeWorldModel (LeWM)

Maes, Le Lidec, Scieur, LeCun, Balestriero, *LeWorldModel: Stable End-to-End
Joint-Embedding Predictive Architecture from Pixels*,
[arXiv:2603.19312](https://arxiv.org/abs/2603.19312); reference code
[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT).

LeWM trains a JEPA end-to-end from pixels with two loss terms: next-latent
prediction and SIGReg, which keeps the latents isotropic Gaussian. Here it is
reimplemented on the package's contracts and trained on our data:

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

On SLURM, `source env.sh` and wrap the commands with `bin/ja submit --`
([docs/cluster.md](../../docs/cluster.md)).

## Training

```bash
python projects/lewm/train.py                                   # PushT
python projects/lewm/train.py env=tworoom dataset=tworoom
python projects/lewm/train.py env=point_maze dataset=point_maze
```

## Planning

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

Results: [reproduction.md](reproduction.md).
