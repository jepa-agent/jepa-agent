# Reproduction: LeWM trained from scratch

This page shows you how to train LeWM (arXiv:2603.19312) from scratch and plan
with it, under the v0.1 benchmark protocols and under LeWM's own CEM settings.
The comparison model is the v0.1 DINO-WM checkpoint.

The main results use held-out goals, so they are not directly comparable with
the paper's PushT number, whose goals come from LeWM's training file.
[Comparison with the paper](#comparison-with-the-paper) gives the train-split
result and its command.

## Faithfulness to the reference code

A one-off check outside the repo loaded the released `quentinll/lewm-pusht`
weights into the reference modules (`lucas-maes/le-wm` at `8edfeb3`, with HF
`ViTModel`) and into the port, then ran both on the same random frames and
actions.

| output | max abs difference |
|---|---|
| encoder latents | 0 |
| action embeddings | 0 |
| predictor outputs | 0 |
| 8-step autoregressive rollout (1 and 3 seed frames) | 1.6e-6 |

Per-module parameter counts equal the released model's, and `per_frame` SIGReg
equals LeWM's own SIGReg on the same latents and slices. Tests pin both facts.

## Training

Train one run per env and seed on one GPU with the `training=lewm` defaults:
batch 128, 4-frame windows (3 history + 1), frameskip 5 and 10 epochs. The
results use seeds 0, 1 and 2.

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

Both protocol sets run on the same checkpoints.

- **GD, CEM and MPC** are the v0.1 benchmark suites in `benchmarks/v0.1/`, with
  the LeWM checkpoint in place of the DINO-WM one. They keep the task file (50
  episodes, goal 25 env steps ahead) and the planner configs. MPC uses
  `objective=all`, except on PushT, where it uses `objective=staged`.
- **Their CEM** is `plan_lewm_cem`, which follows LeWM's `config/eval`. It runs
  CEM with 300 samples, 30 iterations, top 30 and initial variance 1 over 5
  action blocks, and executes the whole plan before replanning, for 50 env
  steps in all. The cost is the last predicted latent's distance to the goal,
  and success counts at any env step.

To run a v0.1 suite, set the spec's `checkpoint.path` and `sha256` to the LeWM
checkpoint and run `bin/ja bench run <spec>`. The committed
`benchmarks/v0.1/<env>-mpc-lewm.yaml` specs already hold the seed-0 LeWM
checkpoint. For GD and CEM, point copies of the `<env>-gd.yaml` and
`<env>-cem.yaml` specs at the same checkpoint.

```bash
cp benchmarks/v0.1/pusht-gd.yaml benchmarks/v0.1/pusht-gd-lewm.yaml
sha256sum <run>/checkpoints/model_latest.pt
# in the copy, set suite to pusht-gd-lewm, checkpoint.path to the checkpoint
# and checkpoint.sha256 to its digest, in quotes
bin/ja bench run benchmarks/v0.1/pusht-gd-lewm.yaml
```

## Results

With MPC, LeWM beats DINO-WM on PointMaze UMaze and PushT and trails it on
PointMaze Medium and TwoRoom. The table gives planning success (%) on the v0.1
task sets, which use held-out goals. Each model is its seed-0 checkpoint, and
each value is the mean over eval seeds 100, 101 and 102.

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

Across the three LeWM training seeds, MPC at eval seed 100 gives (mean ± sd)
UMaze 97.3 ± 1.2, Medium 86.7 ± 5.8, TwoRoom 66.7 ± 3.1 and PushT 90.7 ± 1.2.

GD and MPC are deterministic up to GPU nondeterminism, so reruns on the same
checkpoint and tasks can differ by a few episodes (UMaze GD gave 32 and 24).

## Comparison with the paper

On train-split PushT goals, as in the paper, their CEM gives 92.7 ± 1.2 over
the three training seeds, against the paper's 96.0 ± 2.8 (Tab. 5). LeWM's PushT
evaluation samples goals from the file it trains on, `pusht_expert_train`, and
its `train_split: 0.9` holds out data only for the validation loss. On the
held-out goals of the results table, the same planner gives 92.0 and MPC 90.0.

The planner samples tasks from the dataset's `val` directory. To plan on
train-split goals, make a directory whose `train` and `val` both link to
`pusht_noise/train`, and pass it as the data path.

```bash
d=/path/to/pusht-train-goals     # a new directory outside the checkout
mkdir -p "$d"
ln -s "$DATASET_DIR/pusht_noise/train" "$d/train"
ln -s "$DATASET_DIR/pusht_noise/train" "$d/val"
python projects/lewm/plan.py --config-name=plan_lewm_cem ckpt_path=<run>/checkpoints/model_latest.pt \
    dataset.data_path="$d" task_source=dset seed=100
```

The paper's TwoRoom is stable-worldmodel's env, not the DINO-WM wall used here.
On it LeWM is also below DINO-WM, at about 87 against 100 (Fig. 6), and the
paper attributes the gap to SIGReg in a low-dimensional environment. The paper
has no point-maze results.
