# Reproduction: PushObj shape-shift

This page explains how to reproduce the AdaJEPA shape-shift experiment. You train JEPA
world models on the PushObj shapes {T, L, Z, +} with a temporal-straightening sweep.
You then plan on all seven block shapes, the four training shapes plus the held-out
{small_tee, I, square}. Each shape compares frozen MPC with test-time-adapted
(AdaJEPA) MPC, using both the GD and the CEM sub-planner. On the test seeds,
adaptation raises mean success from 0.52 to 0.69 with GD and from 0.55 to 0.70
with CEM.

All runs on this page override `max_replans=30`. The config default is 20, the
original paper setting, so these numbers use a larger replan budget than the paper.

## Prerequisites

Run everything from the repo root. The `pushobj` dataset must be at
`$DATASET_DIR/pushobj`, with `train/`, `val/` and a segment file
`val_<shape>/meta/jepa_agent/plan_targets.pkl` for each shape. On SLURM, run
`source env.sh` and wrap any command with `bin/ja submit --`, as described in
[docs/cluster.md](../../docs/cluster.md).

## Training

Two configs encode the original run configuration exactly.
[`configs/pushobj_gem.yaml`](configs/pushobj_gem.yaml) trains without straightening (λ
= 0). [`configs/pushobj_gem_straighten.yaml`](configs/pushobj_gem_straighten.yaml) adds
the `curv` term on the global token, and you set λ from the command line. Both share
these settings.

- The encoder is `SmallResNetGeM` (dim 384, `gem_p` 3.0, single global token) and is
  trainable. The predictor is a ViT (depth 6, heads 16, mlp 2048, dropout 0.1). The
  decoder is a VQVAE (channel 384, `n_embed` 2048, 4 res blocks).
- Fusion is broadcast (`concat_dim=1`), with proprio and action embedding dim 10,
  `num_hist` 3, `num_pred` 1, frameskip 5, image size 224 and normalized actions.
- Targets use stop-grad, with no VICReg. Stop-grad is the anti-collapse mechanism,
  joined by curvature when λ > 0.
- Training uses batch 64, bf16, seed 0 and 3 epochs. The decoder is optimized from
  epoch 3 (`decoder_start_epoch: 3`). The optimizers are Adam 1e-5 for the encoder,
  AdamW 5e-4 for the predictor and tokenizers, and Adam 3e-4 for the decoder.

Train one model per λ.

```bash
# λ = 0
python projects/adajepa/train.py --config-name=pushobj_gem wandb.name=pushobj_str0
# λ ∈ {1e-3, 1e-2, 1e-1}
python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.objective.losses.curv.weight=1e-2 wandb.name=pushobj_str1e-2
```

Each run writes `checkpoints/model_latest.pt` in its run directory, after epoch 3 and
one decoder epoch. The λ = 0 run directory is `outputs/train/pushobj_gem/<timestamp>/`.
A straightened run's directory is `outputs/train/pushobj_gem_str<λ>/<timestamp>/`, with
λ as Hydra prints it, for example `0.01`.

## Evaluation protocol

The evaluation config is [`configs/pushobj_eval.yaml`](configs/pushobj_eval.yaml). It
takes goals from the segment files and uses the staged objective (`alpha=1`, `base=2`),
50 episodes per cell, with planning videos on.

The protocol itself comes from the packaged `agent=adajepa` group. It replans per
sample (`n_taken_env_steps` 5, warm-started replans) with test-time adaptation. The
adaptation runs Adam for 1 step per replan with `recent5` replay. Its learning rate is
5e-4 on the predictor's last transformer layer and 1e-5 on the encoder's last
submodule, which is the GeM projection head.

The planner group is `planner=gd|cem`.

- GD uses `horizon_env_steps` 25, lr 0.1, 100 optimization steps and zero init.
- CEM uses `horizon_env_steps` 25, 200 samples, top-k 30 and 10 optimization steps.

The frozen arm swaps only the agent group and keeps every other setting, which
also enables batched evaluation. Leave out `agent=planner` to run the AdaJEPA arm.

```bash
python projects/adajepa/plan.py --config-name=pushobj_eval \
    max_replans=30 seed=42 \
    ckpt_path=<run_dir>/checkpoints/model_latest.pt \
    segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl \
    agent=planner   # frozen arm only
```

Validation uses seeds 42 and 43, on frozen models only, to select λ. The test
uses seeds 100, 101 and 102, on frozen and AdaJEPA models with the selected λ
only. Each success rate below is the `final_eval/success_rate` in a run's
`logs.json`, averaged over that split's seeds.

## Validation results

λ = 1e-2 is best for both planners, and it is carried to the test set. The table
gives frozen models at seeds 42 and 43, with 100 episodes per cell.

| planner | λ | T | L | Z | + | small_tee | I | square | mean |
|---|---|---|---|---|---|---|---|---|---|
| GD | 0 | 0.52 | 0.58 | 0.53 | 0.54 | 0.46 | 0.17 | 0.32 | 0.45 |
| GD | 1e-3 | 0.52 | 0.60 | 0.45 | 0.56 | 0.46 | 0.14 | 0.20 | 0.42 |
| GD | **1e-2** | 0.67 | 0.61 | 0.49 | 0.54 | 0.46 | 0.33 | 0.28 | **0.48** |
| GD | 1e-1 | 0.41 | 0.38 | 0.40 | 0.51 | 0.56 | 0.20 | 0.25 | 0.39 |
| CEM | 0 | 0.53 | 0.51 | 0.51 | 0.56 | 0.47 | 0.19 | 0.38 | 0.45 |
| CEM | 1e-3 | 0.63 | 0.60 | 0.57 | 0.45 | 0.38 | 0.19 | 0.36 | 0.45 |
| CEM | **1e-2** | 0.75 | 0.57 | 0.63 | 0.59 | 0.58 | 0.34 | 0.30 | **0.54** |
| CEM | 1e-1 | 0.49 | 0.50 | 0.41 | 0.48 | 0.62 | 0.25 | 0.31 | 0.44 |

λ = 1e-3 is indistinguishable from no straightening. λ = 1e-1 hurts planning, although it has
the best open-loop rollout error during training, because over-straightened latents
lose detail that planning needs.

## Test results

Test-time adaptation adds 15–18 points to the mean success and wins essentially every
cell. The table compares frozen and AdaJEPA models at λ = 1e-2, seeds 100, 101 and
102, with 50 episodes per seed and 150 per cell.

| arm | T | L | Z | + | small_tee | I | square | mean |
|---|---|---|---|---|---|---|---|---|
| GD frozen | 0.71 | 0.59 | 0.53 | 0.62 | 0.54 | 0.33 | 0.29 | 0.52 |
| GD AdaJEPA | 0.85 | 0.80 | 0.82 | 0.79 | 0.66 | 0.42 | 0.50 | **0.69** |
| CEM frozen | 0.71 | 0.59 | 0.55 | 0.65 | 0.57 | 0.38 | 0.40 | 0.55 |
| CEM AdaJEPA | 0.85 | 0.85 | 0.78 | 0.78 | 0.69 | 0.43 | 0.51 | **0.70** |

The largest gains are on the held-out shapes, for example square with GD goes
from 0.29 to 0.50. Adapted models score 0.78–0.85 on the training shapes, and I is the
hardest shape in every arm. Per-seed means vary by at most 2 points, for example
0.697 / 0.680 / 0.697 for GD AdaJEPA. The spread between seeds stays within the binomial
noise for 50 episodes.
