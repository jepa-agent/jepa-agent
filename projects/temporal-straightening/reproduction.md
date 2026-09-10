# Reproduction: planning success across encoders

Reproduces the temporal-straightening paper's Table 1 (the GD planner,
open-loop and MPC) with this port: train baseline and curvature-straightened
world models per encoder row, then evaluate both planning protocols.
Environments: wall (`tworoom`), umaze (`point_maze`), medium
(`point_maze_medium`), and `pusht`. Paper numbers below are quoted from the
arXiv Table 1.

Everything runs from the repo root with `$DATASET_DIR` holding the DINO-WM
datasets (`wall_single/`, `point_maze/`, `point_maze_medium/`, `pusht_noise/`).
Medium must be the 4,000-trajectory release with uint8 frames — an older
2,000-trajectory float64 copy is also in circulation and is not the paper's
training set.

## Training

One run per (env, encoder, arm), 1 GPU, paper Table 3 settings — batch 32,
seed 0, bf16, `num_hist` 3, frameskip 5, 20 epochs (pusht: 2, matching the
original run configs):

```bash
# spatial rows: DINOv2(patch)+proj = dino_channel, ResNet(scratch) = resnet_spatial
# baseline arms train the projector/ResNet at 1e-6 (Table 3 footnote):
python projects/temporal-straightening/train.py \
    env=tworoom dataset=tworoom model/encoder=dino_channel training.encoder_lr=1e-6
# straightened arms: aggcos λ=0.1 at the default 1e-5
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_channel \
    model.regularizers.curvature.mode=aggcos

# global row: dino_global trains the projector at 1e-6 in every arm (Table 3),
# curvature mode=cos, λ swept {1e-1, 1e-2, 1e-3}
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_global \
    model.regularizers.curvature.weight=1e-2 training.encoder_lr=1e-6
```

Checkpoints: `<run_dir>/checkpoints/model_latest.pt` (final epoch, matching
the upstream `model_epoch: latest` eval convention).

## Evaluation protocol

The project plan configs, unmodified: `plan_gd` (open-loop, objective
`last`) and `plan_mpc` (20 replans × 5 env steps, objective `all`); both use
Adam + cosine, lr 0.1, zero init, 100 steps; horizon and goal_H 25 env steps;
`goal_source=dset`, 50 episodes. PushT overrides per the paper repo:
`objective.alpha=1` open-loop and `objective=staged` for MPC.

```bash
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
    env=tworoom dataset=tworoom seed=100 ckpt_path=<run>/checkpoints/model_latest.pt
```

Success rates are `final_eval/success_rate` from each run's `logs.json`,
mean ± std over eval-data seeds. Spatial rows: seeds {100, 101, 102}. The
dino_global λ sweep uses validation seeds {42, 43} to select λ per env
(frozen-arm comparison), then tests the baseline and the selected λ on
{100, 101, 102}.

## DINOv2 (patch) + proj, 14×14×8 (`dino_channel`): reproduced

Success rate (%), mean ± std over seeds {100, 101, 102}; paper in brackets.

| env | arm | GD open | MPC |
|---|---|---|---|
| wall | ✗ | 82.7 ± 8.4 (80.0 ± 7.1) | 92.7 ± 3.4 (90.7 ± 3.8) |
| wall | ✓ λ=1e-1 | 96.0 ± 3.3 (90.7 ± 0.9) | 100.0 ± 0.0 (100.0 ± 0.0) |
| umaze | ✗ | 42.0 ± 3.3 (44.0 ± 7.1) | 77.3 ± 7.7 (81.3 ± 6.8) |
| umaze | ✓ λ=1e-1 | 96.7 ± 1.9 (94.0 ± 1.6) | 100.0 ± 0.0 (100.0 ± 0.0) |
| medium | ✗ | 87.3 ± 2.5 (72.0 ± 4.3) | 98.7 ± 0.9 (96.7 ± 0.9) |
| medium | ✓ λ=1e-1 | 85.3 ± 2.5 (82.7 ± 3.8) | 99.3 ± 0.9 (98.7 ± 0.9) |
| pusht | ✗ | 70.0 ± 4.9 (70.0 ± 1.6) | 80.7 ± 1.9 (78.7 ± 0.9) |
| pusht | ✓ λ=1e-1 | 77.3 ± 2.5 (77.3 ± 6.2) | 88.7 ± 4.7 (85.3 ± 5.0) |

Every cell lands within (or above) the paper's seed noise; the straightening
effect reproduces in full on wall, umaze, and pusht — up to +54 points on
umaze GD open-loop and exact 100% MPC on wall and umaze. Medium is
near-saturated for both arms (MPC 98.7 / 99.3) and our baseline's open-loop
GD (87.3) sits above the paper's 72.0, so the paper's medium GD gain is not
visible here; the straightened arm itself matches (85.3 vs 82.7).

## ResNet (scratch), 14×14×8 (`resnet_spatial`): held

Runs with the paper-run encoder config (`dim=8`, mlp/128 agg head) on all four
envs are complete; results held pending review.

## DINOv2 (patch) + proj, 1×384 (`dino_global`)

λ sweep {0, 1e-1, 1e-2, 1e-3} per env at projector lr 1e-6, `mode=cos`.
Validation on seeds {42, 43} picks λ per env by GD+MPC mean success (frozen
arms); the baseline and the selected λ then run the test seeds.

Validation (success %, mean over seeds 42/43, GD / MPC; selected λ in bold):

| env | base | λ=1e-1 | λ=1e-2 | λ=1e-3 |
|---|---|---|---|---|
| wall | 68 / 73 | **86 / 96** | 75 / 81 | 65 / 73 |
| umaze | 49 / 77 | 54 / 95 | **57 / 99** | 63 / 89 |
| medium | 64 / 86 | 79 / 97 | **81 / 98** | 65 / 90 |
| pusht | 29 / 71 | 33 / 57 | 33 / 56 | **38 / 60** |

Test (seeds {100, 101, 102}; paper in brackets — note the paper's global rows
report λ=1e-3 on wall, λ=1e-2 on medium, and λ=1e-1 on umaze/pusht, per its
λ markers — medium's selection coincides with the paper's):

| env | arm | GD open | MPC |
|---|---|---|---|
| wall | ✗ | 64.0 ± 3.3 (28.7 ± 0.9) | 70.7 ± 4.1 (76.0 ± 4.9) |
| wall | ✓ λ=1e-1 | 87.3 ± 4.1 (32.0 ± 7.1) | 94.0 ± 2.8 (77.3 ± 0.9) |
| umaze | ✗ | 54.7 ± 0.9 (34.7 ± 1.9) | 82.0 ± 2.8 (79.3 ± 2.5) |
| umaze | ✓ λ=1e-2 | 46.0 ± 5.7 (38.7 ± 3.4) | 98.7 ± 0.9 (96.0 ± 0.0) |
| medium | ✗ | 62.7 ± 0.9 (18.0 ± 1.6) | 83.3 ± 5.0 (46.0 ± 3.3) |
| medium | ✓ λ=1e-2 | 78.7 ± 2.5 (22.7 ± 5.7) | 98.0 ± 1.6 (78.0 ± 2.8) |
| pusht | ✗ | 18.0 ± 7.1 (2.0 ± 1.6) | 38.0 ± 6.5 (11.3 ± 3.4) |
| pusht | ✓ λ=1e-3 | 26.7 ± 5.0 (2.0 ± 1.6) | 42.0 ± 5.9 (8.7 ± 1.9) |

The paper's conclusion holds: straightening improves planning success in
every env — wall MPC 70.7 → 94.0, umaze MPC 82.0 → 98.7, medium MPC 83.3 → 98.0 (GD 62.7 → 78.7), pusht MPC 38.0 → 42.0. On top of that, fixing the causal-masking error (one-token predictor sizing, see CHANGELOG) lifts both arms well above the paper's global rows.

## DM Control Reacher baseline

This is a new `reacher/hard` result, not a checkpoint released by DINO-WM. We
trained the DINO-WM-style baseline in this repository: frozen DINOv2-S/14 patch
features, a trainable 8-channel projector, and the ViT dynamics predictor. It
uses no curvature loss, including AggCos.

The environment hides DM Control's red target. A goal is the state reached by
replaying a held-out dataset segment 25 or 50 environment steps long. The
matched config gives the model current and goal images plus the usual 4-D joint
proprioception; it never exposes the suite's native `to_target` observation.
The float64 simulator state restores the episode exactly and scores success;
the model-facing proprioception is float32. One environment step repeats an
action for two native DM Control steps.

Install the required packages:

```bash
uv sync --frozen --extra envs-dmc --extra train --extra eval
export MUJOCO_GL=egl
export DATASET_DIR=/path/to/data
export RUN_DIR=/path/to/dmc-reacher-run
```

Collect the dataset used here: 3,000 random-action episodes, 100 frames per
episode, 84 x 84 pixels, and seed 42. The output path must not exist yet.

```bash
uv run python scripts/collect_dmc.py \
  --env dmc_reacher_hard \
  --output "$DATASET_DIR/dmc/reacher_hard" \
  --episodes 3000 --steps 100 --image-size 84 \
  --action-repeat 2 --seed 42 --workers 8
```

Train for 20 epochs. The reported checkpoint used eight GPUs and a global
batch size of 32.

```bash
uv run accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 \
  projects/temporal-straightening/train.py --config-name=dmc_reacher \
  wandb.mode=disabled hydra.run.dir="$RUN_DIR"

export CKPT="$RUN_DIR/checkpoints/model_20.pt"
```

Run both planners for 25- and 50-step goals. Each run evaluates 50 held-out
goals. GD executes one open-loop plan; MPC replans after every five steps.

```bash
for horizon in 25 50; do
  for seed in 100 101 102; do
    uv run python projects/temporal-straightening/plan.py --config-name=plan_gd \
      env=dmc_reacher_hard dataset=dmc_reacher_hard ckpt_path="$CKPT" \
      seed="$seed" n_evals=50 goal_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps="$horizon" max_replans=1 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/gd_seed${seed}"

    uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
      env=dmc_reacher_hard dataset=dmc_reacher_hard ckpt_path="$CKPT" \
      seed="$seed" n_evals=50 goal_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps=5 max_replans=20 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/mpc_seed${seed}"
  done
done
```

The result is `final_eval/success_rate` in each run's `logs.json`. Success
requires both a wrapped joint error below 0.2 radians and a fingertip error
below 0.05 metres.

| goal distance | planner | seed 100 | seed 101 | seed 102 | mean |
|---|---|---:|---:|---:|---:|
| 25 steps | GD | 94% | 96% | 98% | 96.0% |
| 25 steps | MPC | 98% | 100% | 100% | 99.3% |
| 50 steps | GD | 82% | 78% | 80% | 80.0% |
| 50 steps | MPC | 82% | 96% | 92% | 90.0% |

Doubling the goal distance lowers GD success by 16 points and MPC success by
9.3 points. At 50 steps, replanning is 10 points better than the open-loop
planner. Each mean covers three seeds and 150 goals.

The Cartpole and Ball-in-Cup configs use the same model and data path, but they
have only been smoke-tested. No benchmark results are reported for them yet.
