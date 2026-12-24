# LeWorldModel (LeWM)

LeWM trains a JEPA end-to-end from pixels with two loss terms, next-latent
prediction and SIGReg, which keeps the latents isotropic Gaussian. This project
reimplements LeWM with jepa-agent's components, trains it on the repo's
datasets and plans with it. [reproduction.md](reproduction.md) compares it with
DINO-WM.

The paper is Maes, Le Lidec, Scieur, LeCun, Balestriero, *LeWorldModel: Stable
End-to-End Joint-Embedding Predictive Architecture from Pixels*
([arXiv:2603.19312](https://arxiv.org/abs/2603.19312)), with reference code in
[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT).

## Components

| LeWM | jepa-agent |
|---|---|
| ViT-tiny (patch 14, 224 px) from scratch, CLS token, BatchNorm projector | `ViTEncoder` (`model/encoder=vit_tiny`) |
| action embedder over the 5 frameskip actions | `ActionEmbedder` |
| causal AdaLN-zero predictor over 3 frames + BatchNorm output MLP | `AdaLNPredictor` (`model/predictor=adaln`) |
| MSE to the next latent (target not detached) + 0.09 · SIGReg per frame | `pred_mse` (`target: online`) + `sigreg` (`per_frame: true`, 1024 slices) |
| AdamW 5e-5, wd 1e-3, warmup-cosine, grad clip 1, batch 128, bf16, 10 epochs | `training=lewm` |

```text
# sketch of JEPAWorldModel.forward under model/objective/lewm.yaml, on one 4-frame window
z = encode(frames)                         # one CLS latent per frame
z_pred = predict(z[:, :3], act[:, :3])     # the next latent of each history frame
loss = mse(z_pred, z[:, 1:])               # pred_mse, target: online, so z[:, 1:] is not detached
     + 0.09 * mean over frames t of sigreg(z[:, t])
# sigreg(x): project x onto 1024 random unit directions, redrawn every training step, and
# score how far each projection's distribution is from N(0, 1) (the Epps-Pulley statistic)
```

## Setup

```bash
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/data   # pusht_noise/, wall_single/, point_maze/
```

On Slurm, run `source env.sh` and prefix each command with `bin/ja submit --`,
as described in [docs/cluster.md](../../docs/cluster.md).

## Training

```bash
python projects/lewm/train.py                                   # PushT
python projects/lewm/train.py env=tworoom dataset=tworoom
python projects/lewm/train.py env=point_maze dataset=point_maze
```

## Planning

`plan_gd`, `plan_cem` and `plan_mpc` run the
[reproduction protocols](reproduction.md#planning-protocols), and
`plan_lewm_cem` runs LeWM's own CEM settings. The configs default to PushT and
its reproduction settings. If you plan on another env, add `env=<env> dataset=<env>`,
and also `objective=all` for `plan_mpc`.

```bash
# ckpt_path must be absolute: the job runs in its own output directory
python projects/lewm/plan.py --config-name=plan_gd  ckpt_path=<run>/checkpoints/model_latest.pt
python projects/lewm/plan.py --config-name=plan_cem ckpt_path=...
python projects/lewm/plan.py --config-name=plan_mpc ckpt_path=...
# LeWM's settings: CEM 300 samples x 30 iterations, 2 plans of 25 env steps
python projects/lewm/plan.py --config-name=plan_lewm_cem ckpt_path=...
```
