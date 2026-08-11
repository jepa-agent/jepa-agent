# Reproduction: PushObj shape-shift

Reproduces the AdaJEPA shape-shift experiment: train JEPA world models on the
PushObj shapes {T, L, Z, +} with a temporal-straightening sweep, then plan on
all seven block shapes — the four training shapes plus held-out {small_tee, I,
square} — comparing frozen MPC against test-time-adapted (AdaJEPA) MPC with
both GD and CEM sub-planners.

Everything below runs from the repo root with the `pushobj` dataset available
at `$DATASET_DIR/pushobj` (`train/`, `val/`, and per-shape
`val_<shape>/plan_targets.pkl` segment files). On SLURM clusters, wrap any
command with `scripts/torch/container_run.sbatch` (see its header for the
`SIF`/`SINGULARITYENV_*` variables).

## Training

Configs: [`configs/pushobj_gem.yaml`](configs/pushobj_gem.yaml) (no
straightening, λ = 0) and
[`configs/pushobj_gem_straighten.yaml`](configs/pushobj_gem_straighten.yaml)
(adds the curvature regularizer, `mode=cos`; λ set from the CLI). Both encode
the original run configuration exactly:

- encoder `SmallResNetGeM` (dim 384, `gem_p` 3.0, single global token),
  trainable; predictor ViT (depth 6, heads 16, mlp 2048, dropout 0.1);
  decoder VQVAE (channel 384, `n_embed` 2048, 4 res blocks)
- `FeatureConcat` conditioning (`concat_dim=1`), proprio + action emb dim 10,
  `num_hist` 3, `num_pred` 1, frameskip 5, image size 224, normalized actions
- stop-grad targets, no VICReg; anti-collapse = stop-grad (+ curvature when
  λ > 0)
- batch 64, bf16, seed 0, 3 epochs, decoder optimized from epoch 3
  (`decoder_start_epoch: 3`); Adam 1e-5 (encoder), AdamW 5e-4 (predictor,
  tokenizers), Adam 3e-4 (decoder)

```bash
# λ = 0
python projects/adajepa/train.py --config-name=pushobj_gem wandb.name=pushobj_str0
# λ ∈ {1e-3, 1e-2, 1e-1}
python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.regularizers.curvature.weight=1e-2 wandb.name=pushobj_str1e-2
```

Checkpoints land in `outputs/train/<wandb.name>/checkpoints/model_latest.pt`
(epoch 3, one decoder epoch).

## Evaluation protocol

Config: [`configs/pushobj_eval.yaml`](configs/pushobj_eval.yaml) — segments
goal source, staged objective (`alpha=1`, `base=2`), 50 episodes per cell,
planning videos on. Planners come from the packaged configs
`planner=adajepa_gd|adajepa_cem`: per-sample MPC (`n_taken_actions` 5,
warm-started replans) with test-time adaptation — Adam, 1 step per MPC
iteration, lr 5e-4 (predictor last transformer layer) / 1e-5 (encoder last
submodule = the GeM projection head), `recent5` replay. Sub-planners: GD
(horizon 25, lr 0.1, 100 opt steps, zero init) and CEM (horizon 25, 200
samples, top-k 30, 10 opt steps). All runs here override `planner.max_iter=30`
(config default is 20, the original paper setting).

The **frozen** arm swaps only the planner class and keeps every other setting,
which also enables batched evaluation:

```bash
python projects/adajepa/plan.py --config-name=pushobj_eval \
    planner=adajepa_gd planner.max_iter=30 seed=42 \
    ckpt_path=outputs/train/pushobj_str1e-2/checkpoints/model_latest.pt \
    segments_path=$DATASET_DIR/pushobj/val_T/plan_targets.pkl \
    planner._target_=jepa_agent.planning.mpc.MPCPlanner   # frozen arm only
```

Seed split: **validation = seeds 42, 43** (frozen models only, used to select
λ) and **test = seeds 100, 101, 102** (frozen + AdaJEPA, selected λ only).
Success rates below are the `final_eval/success_rate` of each run's
`logs.json`, averaged over that split's seeds.

## Validation: selecting λ (frozen models, seeds 42/43, 100 episodes/cell)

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

**λ = 1e-2 is best for both planners** and is carried to the test set. Notes:
λ = 1e-3 is indistinguishable from no straightening, and λ = 1e-1 *hurts*
planning despite having the best open-loop rollout error during training —
over-straightened latents lose planning-relevant detail.

## Test: frozen vs. AdaJEPA (λ = 1e-2, seeds 100/101/102, 150 episodes/cell)

| arm | T | L | Z | + | small_tee | I | square | mean |
|---|---|---|---|---|---|---|---|---|
| GD frozen | 0.71 | 0.59 | 0.53 | 0.62 | 0.54 | 0.33 | 0.29 | 0.52 |
| GD AdaJEPA | 0.85 | 0.80 | 0.82 | 0.79 | 0.66 | 0.42 | 0.50 | **0.69** |
| CEM frozen | 0.71 | 0.59 | 0.55 | 0.65 | 0.57 | 0.38 | 0.40 | 0.55 |
| CEM AdaJEPA | 0.85 | 0.85 | 0.78 | 0.78 | 0.69 | 0.43 | 0.51 | **0.70** |

Test-time adaptation adds **+15–18 points mean** and wins essentially every
cell, with the largest gains on the held-out shapes (square: 0.29 → 0.50 for
GD). Training shapes score 0.78–0.85 adapted; I is the hardest shape in every
arm. Per-seed means vary by ≤ 2 points (e.g. GD AdaJEPA: 0.697 / 0.680 /
0.697), and per-cell spread stays within the n=50 binomial noise floor.

## Comparison with the original AdaJEPA results

The original evaluation (same architecture/config, its epoch-3 checkpoint,
`max_iter=20`, seed 100 only, 50 episodes/cell) reports means: GD adaptive
0.65, GD frozen 0.43, CEM adaptive 0.57, CEM frozen 0.42. At matched settings
(`max_iter=20`, seed 100) this port measured GD adaptive 0.66 — reproduction
within noise. The tables above run a few points higher than the original's
because of the longer MPC budget (mi 20 → 30 is worth ≈ +3 points, and
disproportionately helps CEM), three-seed averaging smoothing single-seed
outliers, and an independently trained checkpoint. Every qualitative
conclusion — the size and consistency of the adaptation gain, the
training-vs-held-out shape ordering, and λ = 1e-2 as the best straightening
weight — reproduces.
