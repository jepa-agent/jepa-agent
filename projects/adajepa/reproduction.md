# Reproduction: PushObj shape-shift

This page reproduces the AdaJEPA shape-shift experiment. You train JEPA world
models on the PushObj block shapes T, L, Z and + with a temporal-straightening
sweep. You then plan on those four shapes and on three held-out shapes
(small_tee, I and square), with frozen and with test-time-adapted (AdaJEPA) MPC,
under the GD and the CEM sub-planners. On the test seeds, adaptation raises mean
success from 0.52 to 0.69 with GD and from 0.55 to 0.70 with CEM.

All runs on this page set `max_replans=30`, a larger replan budget than the
config default and the paper's 20.

## Prerequisites

Run everything from the repo root. You need the `pushobj` dataset at
`$DATASET_DIR/pushobj`, with `train/`, `val/` and one segment file per shape at
`val_<shape>/meta/jepa_agent/plan_targets.pkl`. On Slurm, run `source env.sh`
and prefix each command with `bin/ja submit --`, as described in
[docs/cluster.md](../../docs/cluster.md).

## Training

[`pushobj_gem`](configs/pushobj_gem.yaml) trains without straightening (λ = 0).
[`pushobj_gem_straighten`](configs/pushobj_gem_straighten.yaml) adds the `curv`
term on the global token, and you train one model per λ set on the command line.

```bash
# λ = 0
python projects/adajepa/train.py --config-name=pushobj_gem wandb.name=pushobj_str0
# λ ∈ {1e-3, 1e-2, 1e-1}
python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.objective.losses.curv.weight=1e-2 wandb.name=pushobj_str1e-2
```

Both configs share these settings.

| part | setting |
|---|---|
| encoder | `SmallResNetGeM`, dim 384, `gem_p` 3.0, one global token, trained |
| predictor | ViT, depth 6, 16 heads, MLP 2048, dropout 0.1 |
| decoder | VQVAE conv decoder, channel 384, 4 res blocks |
| inputs | 224 px, normalized actions, proprio and action embeddings of dim 10 broadcast onto the token |
| windows | 3 history frames, 1 predicted, frameskip 5 |
| targets | stop-grad, no VICReg |
| schedule | batch 64, bf16, seed 0, 3 epochs, decoder trained from epoch 3 |
| optimizers | Adam 1e-5 for the encoder, AdamW 5e-4 for the predictor and the proprio and action encoders, Adam 3e-4 for the decoder |

Each run writes `checkpoints/model_latest.pt` in its run directory. That is
`outputs/train/pushobj_gem/<timestamp>/` for λ = 0 and
`outputs/train/pushobj_gem_str<λ>/<timestamp>/` otherwise, with λ as Hydra
prints it, for example `0.01`.

## Evaluation protocol

The evaluation config, [`pushobj_eval`](configs/pushobj_eval.yaml), takes goals
from the segment files, plans with the staged objective (`alpha=1`, `base=2`)
and runs 50 episodes.

Its default agent, `agent=adajepa`, is the AdaJEPA arm. It plans each sample
separately, replans every 5 env steps from the previous plan and adapts the
model at each replan.

```text
# sketch of AdaJEPAAdaptation.on_feedback in jepa_agent/agents/adajepa.py, under agent=adajepa
buffer.append(executed segment)     # its frames at the frameskip stride and the actions run
buffer = buffer[-5:]                # replay_buffer: recent5
obs, act = the buffer joined along time
z = wm.encode(obs)                  # with gradient, because finetune_encoder is true
z_tgt = z[:, 1:].detach()           # stop-grad targets, as in training
loss = mean over t of mse(wm.predict(z[:, t:t+3], act[:, t:t+3]), z_tgt[:, t:t+3])
adam.step(loss)                     # steps: 1; the predictor's last transformer block and final
                                    # norm at lr 5e-4, the encoder's GeM projection head at 1e-5
```

The frozen arm adds `agent=planner`, keeps every other setting and runs batched.

The sub-planner is `planner=gd|cem`.

- GD plans 25 env steps ahead with lr 0.1, 100 optimization steps and zero
  initialization.
- CEM plans 25 env steps ahead with 200 samples, top 30 and 10 optimization
  steps.

```bash
# ckpt_path must be absolute: the job runs in its own output directory
python projects/adajepa/plan.py --config-name=pushobj_eval \
    max_replans=30 seed=42 \
    ckpt_path=<run_dir>/checkpoints/model_latest.pt \
    segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl \
    agent=planner   # frozen arm only
```

Validation selects λ on frozen models with seeds 42 and 43, and the test runs
both arms at the selected λ with seeds 100, 101 and 102. Each success rate below
is `final_eval/success_rate` from the run's `logs.json`, averaged over the
split's seeds.

## Validation results

λ = 1e-2 gives the best mean for both planners and goes on to the test set.
Each cell covers 100 episodes of a frozen model.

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

λ = 1e-1 has the best open-loop rollout error during training but hurts
planning.

## Test results

Test-time adaptation raises success in every cell. Both arms use λ = 1e-2, with
150 episodes per cell.

| arm | T | L | Z | + | small_tee | I | square | mean |
|---|---|---|---|---|---|---|---|---|
| GD frozen | 0.71 | 0.59 | 0.53 | 0.62 | 0.54 | 0.33 | 0.29 | 0.52 |
| GD AdaJEPA | 0.85 | 0.80 | 0.82 | 0.79 | 0.66 | 0.42 | 0.50 | **0.69** |
| CEM frozen | 0.71 | 0.59 | 0.55 | 0.65 | 0.57 | 0.38 | 0.40 | 0.55 |
| CEM AdaJEPA | 0.85 | 0.85 | 0.78 | 0.78 | 0.69 | 0.43 | 0.51 | **0.70** |

Per-seed means differ by at most 2 points, within binomial noise for 50
episodes.
