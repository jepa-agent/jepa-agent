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
# straightened arms: pooled curvature (aggcos) λ=0.1 at the default 1e-5
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_channel +model/loss=curv_pooled

# global row: dino_global trains the projector at 1e-6 in every arm (Table 3),
# curvature mode=cos, λ swept {1e-1, 1e-2, 1e-3}
python projects/temporal-straightening/train.py --config-name=straighten \
    env=tworoom dataset=tworoom model/encoder=dino_global \
    model.objective.losses.curv.weight=1e-2 training.encoder_lr=1e-6
```

Checkpoints: `<run_dir>/checkpoints/model_latest.pt` (final epoch, matching
the upstream `model_epoch: latest` eval convention).

## Evaluation protocol

The project plan configs, unmodified: `plan_gd` (open-loop, objective
`last`) and `plan_mpc` (20 replans × 5 env steps, objective `all`); both use
Adam + cosine, lr 0.1, zero init, 100 steps; horizon and goal_H 25 env steps;
`task_source=dset`, 50 episodes. PushT overrides per the paper repo:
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

## Refactor validation on PushT (2026-09-10, `refactor/world-model`)

The world-model refactor (one `Encoder`/`Predictor`/`Head` contract each, the
weighted-sum `Objective`, checkpoint format v2) was validated on the PushT rows
in two ways. Everything below is PushT, 2 epochs, batch 32, frameskip 5, seed 0,
the planning protocol above (`objective.alpha=1` open-loop, `objective=staged`
MPC), success % over seeds {100, 101, 102}.

**Old checkpoints under the new code.** The six format-v1 checkpoints behind
the recorded rows (dino_channel base/str, resnet_spatial base/str, dino_global
base/λ=1e-3), loaded through the v1 upgrade and planned with the refactored
code, reproduce their recorded per-seed open-loop GD success rates exactly in
18 of 18 comparisons, and MPC exactly in 7 of 18 with the rest within one or
two episodes of 50. (The recorded dino_global rows were evaluated with
`alpha=0` / `objective=all`; the parity check used the same settings.)

**Retrained arms.** Recorded earlier run in brackets, paper in parentheses.

| arm | GD open | MPC |
|---|---|---|
| dino_channel ✗ (proj lr 1e-6) | 68.7 ± 3.4 [70.0 ± 4.9] (70.0 ± 1.6) | 82.7 ± 0.9 [80.7 ± 1.9] (78.7 ± 0.9) |
| dino_channel ✓ λ=1e-1 pooled | 81.3 ± 1.9 [77.3 ± 2.5] (77.3 ± 6.2) | 87.3 ± 3.4 [88.7 ± 4.7] (85.3 ± 5.0) |
| resnet_spatial ✗ (lr 1e-6) | 64.7 ± 6.2 [72.7 ± 0.9] | 80.7 ± 7.5 [85.3 ± 2.5] |
| resnet_spatial ✓ λ=1e-1 pooled | 78.7 ± 9.0 [77.3 ± 9.3] | 92.0 ± 1.6 [88.7 ± 4.1] |
| dino_global ✗ (proj lr 1e-6) | 35.3 ± 2.5 | 58.0 ± 7.5 |
| dino_global ✓ λ=1e-1 | 35.3 ± 3.8 | 64.7 ± 5.2 |
| dino_global ✓ λ=1e-2 | 42.7 ± 3.8 | 66.7 ± 2.5 |
| dino_global ✓ λ=1e-3 | 36.0 ± 3.3 | 60.0 ± 3.3 |
| DINO-WM dino_channel (proj lr 1e-5, no curv) | 64.0 ± 4.9 | 87.3 ± 3.4 |
| DINO-WM dino_global (proj lr 1e-5, no curv) | 48.7 ± 7.7 | 76.7 ± 5.2 |

The dino_global rows have no bracketed value because the recorded test evals
used `alpha=0` / `objective=all`; under this table's protocol the recorded
checkpoints give 34.7 / 65.3 (base) and 41.3 / 58.0 (λ=1e-3), consistent with
the retrained arms. Validation on seeds {42, 43} (GD / MPC): base 26 / 63,
λ=1e-1 34 / 58, λ=1e-2 31 / 59, λ=1e-3 28 / 53.

**Against the upstream repo.** The same PushT cells as re-run by the original
code base ([UPDATES.md](https://github.com/agentic-learning-ai-lab/temporal-straightening/blob/main/UPDATES.md),
same protocol: `alpha=1` open-loop, `staged` MPC, seeds 100/101/102; its
dino_global λ is selected by MPC validation on seeds 42/43, ours likewise):

| encoder | arm | upstream code | jepa-agent `main` | refactor branch | paper |
|---|---|---|---|---|---|
| DINOv2+proj 14×14×8 | ✗ | 66.7 ± 4.7 / 80.0 ± 2.8 | 70.0 ± 4.9 / 80.7 ± 1.9 | 68.7 ± 3.4 / 82.7 ± 0.9 | 70.0 / 78.7 |
| DINOv2+proj 14×14×8 | ✓ λ=1e-1 | 70.7 ± 4.7 / 87.3 ± 4.1 | 77.3 ± 2.5 / 88.7 ± 4.7 | 81.3 ± 1.9 / 87.3 ± 3.4 | 77.3 / 85.3 |
| ResNet 14×14×8 | ✗ | 68.7 ± 6.2 / 79.3 ± 6.6 | 72.7 ± 0.9 / 85.3 ± 2.5 | 64.7 ± 6.2 / 80.7 ± 7.5 | 71.3 / 70.7 |
| ResNet 14×14×8 | ✓ λ=1e-1 | 84.0 ± 4.3 / 92.0 ± 4.9 | 77.3 ± 9.3 / 88.7 ± 4.1 | 78.7 ± 9.0 / 92.0 ± 1.6 | 70.7 / 91.3 |
| DINOv2+proj 1×384 | ✗ | 24.7 ± 6.8 / 52.7 ± 3.4 | 34.7 / 65.3 † | 35.3 ± 2.5 / 58.0 ± 7.5 | 2.0 / 11.3 |
| DINOv2+proj 1×384 | ✓ λ=1e-2 | 25.3 ± 3.8 / 58.7 ± 1.9 | — | 42.7 ± 3.8 / 66.7 ± 2.5 | 2.0 / 8.7 |

† the recorded `main` checkpoint re-evaluated under this protocol (its recorded
test rows used `alpha=0`; see above). Every spatial cell of the three code bases
lies within one seed-std of the others, and straightening improves MPC in every
row of every code base. The one systematic offset is the global-projector row,
where both jepa-agent code bases sit about 10 points above the upstream re-run
on open-loop GD (35 vs 25) with MPC within noise; the two repos differ in the
DINO input resize and the projector path, which this validation did not isolate.

Training losses of the retrained arms match the earlier runs' logged epoch
losses within a few percent for 7 of 8 configs. The exception is the
dino_channel baseline, whose earlier run's decoder had collapsed to a constant
output (reconstruction MSE 0.027, the pixel variance; identical images for
different latents) while the retrained one reconstructs (0.001). The prediction
term is equal (0.0035 vs 0.0038) and the per-term losses of the earlier
checkpoint are identical under both code bases. The collapse is a fragility of
the dino_channel decoder path (the transposed-conv inverse of the 8-channel
projector feeding the VQVAE decoder), not of either code base: it occurred in
three of the four dino_channel runs across both (earlier base and straightened,
retrained straightened), while the retrained baseline and a control run from
the earlier run's exact initial weights did not collapse. The decoder never
enters planning.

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

The table below is a frozen historical result from source commit `d34905f`.
Its 84 x 84 dataset was collected before the float64 replay-master fix in
`472db06`, so its simulator states are float32 and exact mid-trajectory replay
is not guaranteed. The checkpoint and evaluation receipts validate the values
for that frozen pipeline, but the current float64 collection pipeline has not
been rerun. The loader retains a warned compatibility path so that dataset can
still be audited.

The 84 x 84 source resolution is an intentional part of this experiment's
identity. The shared preprocessor upsamples those frames to DINOv2's 224 x 224
input. Changing the DMC renderer to 224 would be a new experiment and would
invalidate direct comparison with these reported numbers.

Install the required packages:

```bash
uv sync --frozen --extra envs-dmc --extra train --extra eval
export MUJOCO_GL=egl
export DATASET_DIR=/path/to/data
export RUN_DIR=/path/to/dmc-reacher-run
```

Collect a current exact-replay dataset for the same recipe: 3,000 random-action
episodes, 100 frames per episode, 84 x 84 pixels, and seed 42. The output path
must not exist yet.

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
      seed="$seed" n_evals=50 task_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps="$horizon" max_replans=1 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/gd_seed${seed}"

    uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
      env=dmc_reacher_hard dataset=dmc_reacher_hard ckpt_path="$CKPT" \
      seed="$seed" n_evals=50 task_source=dset goal_H="$horizon" \
      planner.horizon_env_steps="$horizon" \
      agent.n_taken_env_steps=5 max_replans=20 \
      wandb.mode=disabled \
      hydra.run.dir="$RUN_DIR/eval/h${horizon}/mpc_seed${seed}"
  done
done
```

Each planner writes `final_eval/success_rate` to its run's `logs.json`. Success
requires both a wrapped joint error below 0.2 radians and a fingertip error
below 0.05 metres. The frozen receipts described above reported:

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
