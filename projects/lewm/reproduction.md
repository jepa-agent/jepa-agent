# Reproduction: LeWM trained on our data

LeWM (arXiv:2603.19312) trained from scratch with `training=lewm` in our
envs on our data, then planned with our protocols and with LeWM's own CEM
settings. The comparison is the DINO-WM checkpoint of the v0.1 benchmark
under the same protocols. Issue #116 records the recipe and where the paper and
the reference code disagree.

## Faithfulness to the reference code

Checked once outside the repo with the released `quentinll/lewm-pusht`
weights loaded into both the reference modules (`lucas-maes/le-wm` @
`8edfeb3` with HF `ViTModel`) and ours, on random frames and actions:

| output | max abs difference |
|---|---|
| encoder latents | 0 |
| action embeddings | 0 |
| predictor outputs | 0 |
| 8-step autoregressive rollout (1 and 3 seed frames) | 1.6e-6 |

Per-module parameter counts equal the released model's, and `per_frame`
SIGReg equals LeWM's own SIGReg on the same latents and slices; both are
pinned in tests.

## Training

One run per (env, seed), 1 GPU, `training=lewm` unchanged: batch 128, 4-frame
windows (3 history + 1), frameskip 5, 10 epochs, seeds 0, 1, 2.

```bash
python projects/lewm/train.py env=<env> dataset=<env> training.seed=<seed>
```

| env | data | steps / epoch |
|---|---|---|
| PushT | DINO-WM `pusht_noise` (18,685 episodes, the paper's PushT data) | 15,483 |
| two-room | DINO-WM `wall_single` (1,920 episodes) | 419 |
| point-maze (umaze) | DINO-WM `point_maze` (2,000 episodes) | 1,140 |
| point-maze medium | `point_maze_medium` (the 4,000-trajectory release) | 2,279 |

## Planning protocols

- **GD / CEM / MPC**: the v0.1 benchmark suites (`benchmarks/v0.1/`), with the
  LeWM checkpoint in place of the DINO-WM one. They use the same task file
  (50 episodes, goal 25 env steps ahead) and the same planner configs: MPC
  optimizes `objective=all`, except PushT, which uses `objective.alpha=1`
  open-loop and `objective=staged` for MPC. Run each suite with
  `bin/ja bench run <spec>`, setting `checkpoint.path` (and its `sha256`) to
  the LeWM checkpoint.
- **their CEM**: `plan_lewm_cem`, LeWM's `config/eval` settings. CEM with 300
  samples, 30 iterations, top 30, initial variance 1, over 5 action blocks.
  The whole plan is executed and then replanned, 50 env steps in all. The cost
  is the last predicted latent's distance to the goal, and success counts at
  any env step.

The committed LeWM suites are `benchmarks/v0.1/<env>-mpc-lewm.yaml`: the
base MPC suite with the seed-0 LeWM checkpoint. The GD and CEM numbers come
from the base `<env>-gd.yaml` / `<env>-cem.yaml` suites with the same
checkpoint.

## Results

Planning success (%) on the v0.1 task sets (held-out goals). Seed-0 checkpoint
of each model, mean over eval seeds 100, 101, 102:

| env | model | GD | CEM | MPC | their CEM |
|---|---|---|---|---|---|
| PointMaze UMaze | LeWM | 24.0 | 88.0 | 96.7 | 99.3 |
| PointMaze UMaze | DINO-WM | 54.0 | 80.7 | 87.3 | 100.0 |
| PointMaze Medium | LeWM | 37.3 | 75.3 | 84.7 | 93.3 |
| PointMaze Medium | DINO-WM | 86.0 | 92.7 | 99.3 | 100.0 |
| TwoRoom | LeWM | 50.0 | 54.7 | 70.0 | 73.3 |
| TwoRoom | DINO-WM | 82.0 | 94.0 | 92.0 | 94.0 |
| PushT | LeWM | 76.0 | 56.7 | 90.0 | 92.0 |
| PushT | DINO-WM | 66.0 | 64.7 | 83.3 | 67.3 |

MPC across the 3 LeWM training seeds (eval seed 100, mean ± sd): UMaze
97.3 ± 1.2, Medium 86.7 ± 5.8, TwoRoom 66.7 ± 3.1, PushT 90.7 ± 1.2. GD and MPC
are deterministic up to GPU nondeterminism. On the same checkpoint and tasks,
reruns differ by up to a few episodes; UMaze GD, for example, gave 32 and 24.

**Against the paper (PushT).** LeWM's own eval samples its goals from the
file it trains on (`pusht_expert_train`; `train_split: 0.9` only holds out
the validation loss). With their CEM on goals sampled from our training split,
the 3 training seeds give 92.7 ± 1.2. The planner samples tasks from the
dataset's `val` directory, so a directory whose `train` and `val` both link to
`pusht_noise/train` gives train-split goals:

```bash
python projects/lewm/plan.py --config-name=plan_lewm_cem ckpt_path=<run>/checkpoints/model_latest.pt \
    dataset.data_path=<dir with train, val -> pusht_noise/train> task_source=dset seed=100
```

The paper reports 96.0 ± 2.8 (Tab. 5). On held-out goals the same planner
gives 92.0 (seed 0, eval seeds 100–102), and our MPC gives 90.0.

The paper's TwoRoom is stable-worldmodel's env, not the DINO-WM wall used
here. There LeWM is also below DINO-WM (about 87 vs 100 in Fig. 6), which the
paper attributes to SIGReg in a low-dimensional environment. The paper has no
point-maze results.
