# Reproduction: LeWM trained on our data

This page explains how to train LeWM (arXiv:2603.19312) from scratch on our data and
plan with it. You train with `training=lewm` in our envs, then plan with our protocols
and with LeWM's own CEM settings. The comparison model is the DINO-WM checkpoint of
the v0.1 benchmark under the same protocols. Issue #116 records the recipe and the
points where the paper and the reference code disagree.

The main results use held-out goals, so they are not directly comparable with the
paper's PushT number. LeWM's own evaluation samples goals from its training file.
[Comparison with the paper](#comparison-with-the-paper) gives the train-split result
and the command that produces it.

## Faithfulness to the reference code

The port was checked once, outside the repo, against the reference code. The released
`quentinll/lewm-pusht` weights were loaded into the reference modules
(`lucas-maes/le-wm` @ `8edfeb3` with HF `ViTModel`) and into ours. Both ran on the same
random frames and actions.

| output | max abs difference |
|---|---|
| encoder latents | 0 |
| action embeddings | 0 |
| predictor outputs | 0 |
| 8-step autoregressive rollout (1 and 3 seed frames) | 1.6e-6 |

Per-module parameter counts equal the released model's. `per_frame` SIGReg equals
LeWM's own SIGReg on the same latents and slices. Tests pin both facts.

## Training

Train one run per (env, seed) on 1 GPU, with `training=lewm` unchanged. That means
batch 128, 4-frame windows (3 history + 1), frameskip 5 and 10 epochs. The results use
seeds 0, 1 and 2.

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

Two sets of protocols run on the same checkpoints: our v0.1 suites and LeWM's own
CEM settings.

- **GD, CEM and MPC** are the v0.1 benchmark suites in `benchmarks/v0.1/`, with the LeWM
  checkpoint in place of the DINO-WM one. They use the same task file, with 50
  episodes and the goal 25 env steps ahead, and the same planner configs. MPC
  optimizes `objective=all`, except on PushT, which uses `objective.alpha=1`
  open-loop and `objective=staged` for MPC.
- **Their CEM** is `plan_lewm_cem`, which uses LeWM's `config/eval` settings. It
  runs CEM with 300 samples, 30 iterations, top 30 and initial variance 1, over 5
  action blocks. The whole plan is executed and then replanned, for 50 env steps
  in all. The cost is the distance from the last predicted latent to the goal, and
  success counts at any env step.

Run each v0.1 suite with `bin/ja bench run <spec>`, and set `checkpoint.path` and its
`sha256` to the LeWM checkpoint. The committed LeWM suites are
`benchmarks/v0.1/<env>-mpc-lewm.yaml`, which are the base MPC suites with the seed-0
LeWM checkpoint. The GD and CEM numbers come from the base `<env>-gd.yaml` and
`<env>-cem.yaml` suites with the same checkpoint.

## Results

With MPC, LeWM beats the DINO-WM checkpoint on PointMaze UMaze and PushT and trails
it on PointMaze Medium and TwoRoom. The table gives planning success (%) on the v0.1 task sets, which use held-out goals.
Each model is its seed-0 checkpoint, and each value is the mean over eval seeds 100,
101 and 102.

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

Across the 3 LeWM training seeds, MPC at eval seed 100 gives (mean ± sd) UMaze 97.3 ±
1.2, Medium 86.7 ± 5.8, TwoRoom 66.7 ± 3.1 and PushT 90.7 ± 1.2.

GD and MPC are deterministic up to GPU nondeterminism. Reruns on the same checkpoint
and tasks differ by up to a few episodes. UMaze GD, for example, gave 32 and 24.

## Comparison with the paper

On train-split PushT goals, as in the paper, their CEM gives 92.7 ± 1.2 over the 3
training seeds, against the paper's 96.0 ± 2.8 (Tab. 5). LeWM's own evaluation on
PushT samples its goals from the file it trains on, `pusht_expert_train`. Its
`train_split: 0.9` only holds out the validation loss. On held-out goals the same planner gives
92.0 (seed 0, eval seeds 100–102), and our MPC gives 90.0.

The planner samples tasks from the dataset's `val` directory. To plan on train-split
goals, make a directory whose `train` and `val` both link to `pusht_noise/train`, and
pass it as the data path.

```bash
python projects/lewm/plan.py --config-name=plan_lewm_cem ckpt_path=<run>/checkpoints/model_latest.pt \
    dataset.data_path=<dir with train, val -> pusht_noise/train> task_source=dset seed=100
```

The paper's TwoRoom is stable-worldmodel's env, not the DINO-WM wall used here. On it
LeWM is also below DINO-WM, at about 87 against 100 in Fig. 6. The paper attributes the
gap to SIGReg in a low-dimensional environment. The paper has no point-maze results.
