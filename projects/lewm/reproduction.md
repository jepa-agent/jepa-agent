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

LeWM: mean ± sd over the 3 training seeds, eval seed 100. DINO-WM: mean over
eval seeds 100, 101, 102 (one checkpoint).

## Results

Planning success (%):

| env | model | GD | CEM | MPC | their CEM |
|---|---|---|---|---|---|
| PushT | LeWM | pending | pending | pending | pending |
| PushT | DINO-WM | 66.0 | 64.7 | 83.3 | 67.3 |
| two-room | LeWM | 51.3 ± 2.3 | 56.7 ± 6.1 | 66.7 ± 3.1 | 72.0 ± 2.0 |
| two-room | DINO-WM | 82.0 | 94.0 | 92.0 | 94.0 |
| point-maze | LeWM | 32.7 ± 3.1 | 88.0 ± 3.5 | 96.0 ± 2.0 | 99.3 ± 1.2 |
| point-maze | DINO-WM | 54.0 | 80.7 | 87.3 | 100.0 |

The paper reports PushT 96.0 ± 2.8 over 3 training seeds (Tab. 5) with its
own eval. Its TwoRoom is stable-worldmodel's env, not DINO-WM's wall used here.
There LeWM is also below DINO-WM (about 87 vs 100 in Fig. 6), which the paper
attributes to SIGReg in a low-dimensional environment.
