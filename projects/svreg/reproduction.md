# Reproduction: SVReg, Slow SVReg and VICReg

This page gives two sets of runs on PushT, PointMaze U-maze and PointMaze Medium. The
paper settings train SVReg, Slow SVReg and VICReg with the encoder learning rate and
regularization weight selected for each cell of the paper's Table 1. The shared recipe
trains every objective with one setting per task, so that arms differ only in the
objective (plus the gated predictor for Slow SVReg and the inverse-dynamics head for
its ID arm), and its results were measured with `main`.

## Prerequisites

Run everything from the repo root. `$DATASET_DIR` must hold `pusht_noise/`,
`point_maze/` and `point_maze_medium/`, each with `train/` and `val/` splits (see
[datasets](../../docs/design/datasets.md)), and for the first-person mazes
`point_maze_ego_umaze_unique/` and `point_maze_ego_medium_unique/`. The top-down maze
paper settings and Reacher read their training collections from the Hub. The top-down
maze planning configs read the paper's planning tasks from the Hub as well and still
load `point_maze/` and `point_maze_medium/` for the planner's dataset. On SLURM, run `source env.sh` and wrap
any command with `bin/ja submit --`, as described in
[docs/cluster.md](../../docs/cluster.md).

## Model and training

Both sets share the task recipes in `configs/paper/<task>/common.yaml`.

- **Encoder.** The mazes use `small_resnet`, a five-block ResNet with BatchNorm and a
  flatten readout. PushT uses `small_resnet_gem`, a five-block ResNet with GroupNorm
  and a learned GeM pooling power initialised at 1 (average pooling). Both project to
  a single latent of width 128, with no proprio encoder and no decoder.
- **Predictor.** The ViT preset (depth 6, 16 heads, MLP 2048, dropout 0.1) predicts
  one frame from 3 history frames. Slow SVReg uses `vit_gated`, a fixed identity copy
  of the latent plus a learned per-channel gate on the residual, initialised at 0.1.
- **Actions.** One frame is 5 env steps, and the five 2D actions of a frame are
  concatenated and fed to a learned 10-dimensional action encoder. PushT trains on
  actions normalized with the DINO-WM statistics (`dataset.stats_from=constants`),
  as the paper's runs did; the repo's default is now the training split's own. The
  mazes train on raw actions (`dataset.normalize_action=false`), as the paper's runs
  did.
- **Optimization.** Batch 32, fp32, Adam for the encoder, AdamW 5e-4 for the predictor
  and action encoder, no learning-rate schedule and no gradient clipping.
- **Budget.** `training.max_steps` ends a run at 50k optimizer steps on PushT, 10k on
  U-maze and 20k on Medium. The final checkpoint is `checkpoints/model_latest.pt`.

## Paper settings

Each file in `configs/paper/<task>/` sets one method's encoder learning rate and floor
weight λ. Slow SVReg sets its slow weight to 1/λ, and VICReg its covariance weight to
0.04 λ. The paper selected each setting by its mean success over six training seeds
on a separate planning seed (seed 7), for each goal set on its own. The table lists the
selected settings with the paper's results, as the mean ± s.d. over six training seeds.
`<method>.yaml` holds the setting selected on hard maze goals, and `<method>_easy.yaml`
the one selected on easy goals where it differs. On U-maze, Slow SVReg uses one setting
for both goal sets.

The top-down maze paper settings train on the paper's own collections, which
`configs/paper/<task>/paper_data.yaml` reads from the Hub:
`hf://jepa-agent/point_maze_umaze_paper5k@0cd03cef` and
`hf://jepa-agent/point_maze_medium_paper20k@3d273d3b`. Each holds one uniform-random
exploration trajectory for training (seed 0; 5k frames on U-maze, 20k on Medium) and
one 5k-frame validation trajectory (seed 42). Stored frames are five env steps apart
and each stored action packs those five raw actions, so these settings use model
frameskip 1, and like the paper's runs they skip the epoch-end validation
(`training.validate_every_x_epoch=0`). The shared recipe reads `main`'s collections.

Every paper setting, top-down and first-person, also uses the paper's sampler
(`training.reshuffle_each_epoch=true` with `training.drop_last=true`). Each epoch draws a fresh permutation of the
training windows from the training seed plus 9999 and drops the incomplete last
batch. The shared recipe keeps `main`'s default order, one fixed permutation with the
last batch kept.

| task | method | goals | config | λ | encoder lr | paper success (%) |
|---|---|---|---|---|---|---|
| U-maze | SVReg | easy | `svreg_easy` | 10 | 5e-4 | 99.7 ± 0.4 |
| U-maze | SVReg | hard | `svreg` | 100 | 1e-4 | 96.4 ± 1.3 |
| U-maze | Slow SVReg | easy | `slow_svreg` | 100 | 1e-4 | 99.7 ± 0.4 |
| U-maze | Slow SVReg | hard | `slow_svreg` | 100 | 1e-4 | 98.7 ± 0.7 |
| U-maze | VICReg | hard | `vicreg` | 1 | 1e-3 | 94.3 ± 2.3 |
| Medium | SVReg | easy | `svreg_easy` | 100 | 1e-4 | 98.0 ± 1.3 |
| Medium | SVReg | hard | `svreg` | 30 | 1e-4 | 81.3 ± 2.3 |
| Medium | Slow SVReg | easy | `slow_svreg_easy` | 10 | 1e-5 | 97.9 ± 0.8 |
| Medium | Slow SVReg | hard | `slow_svreg` | 10 | 1e-3 | 84.7 ± 2.7 |
| Medium | VICReg | hard | `vicreg` | 0.1 | 1e-4 | 77.2 ± 2.3 |
| PushT | SVReg | | `svreg` | 100 | 1e-4 | 75.0 ± 8.6 |
| PushT | Slow SVReg | | `slow_svreg` | 100 | 1e-4 | 87.3 ± 3.8 |
| PushT | VICReg | | `vicreg` | 1 | 1e-5 | 55.0 ± 3.6 |

Train six seeds per cell, then plan each checkpoint with task seeds 100, 101 and 102.

```bash
for s in 0 1 2 3 4 5; do
  python projects/svreg/train.py --config-name=paper/pusht/slow_svreg training.seed=$s
done
run=$PWD/outputs/svreg/paper/pusht/slow_svreg/seed0  # absolute: the planner changes into hydra.run.dir
for seed in 100 101 102; do
  python projects/svreg/plan.py --config-name=paper/plan_pusht seed=$seed \
      ckpt_path=$run/checkpoints/model_latest.pt hydra.run.dir=$run/plan_cem/seed$seed
done
```

The planning configs are `configs/paper/plan_{pusht,umaze,medium}.yaml`, and
`configs/paper/plan_{umaze,medium}_easy.yaml` for easy maze goals. All of them run
CEM MPC with 200 samples, 30 elites and 30 iterations, 20 replans that each execute 5
env steps, and 50 episodes. PushT draws its goals from the validation split, and the
mazes load the paper's own tasks (below).

- PushT uses 25-step goals and a 25-step horizon and the staged objective
  (`objective.alpha=1`), which scores the final predicted step on the first replan
  and all steps afterwards, as in the code of the paper's runs. CEM actions are
  clamped to ±4 in normalized units, the data's action range. The config writes this
  bound in env units, since `raw_action_low` and `raw_action_high` convert through
  the planning dataset's action normalization.
- The mazes use the `all` objective and actions clamped to ±1 in env units. Hard
  goals lie 50 steps ahead and at least 3 maze units from the start along the maze
  (geodesic), with a 50-step horizon. Easy goals lie 25 steps ahead with no distance
  filter, with a 25-step horizon. The plan configs load the paper's own tasks for task
  seeds 100–102 from the collections on the Hub. With `task_source=dset` they draw new
  ones from the validation split of `point_maze/` and `point_maze_medium/`, with the
  goal the frame the env renders after replaying the recorded actions.
  `dataset.normalize_action=false` matches the training run.

Each success rate is `final_eval/success_rate` from a run's `logs.json`, averaged over
the three task seeds and then over the training seeds.

### PushT rerun with this code

The PushT paper configs, trained for three seeds with this code and planned with task
seeds 100–102 (50 episodes each), fall within the paper's spread:

| method | seed 0 | seed 1 | seed 2 | mean ± s.d. | paper (six seeds) |
|---|---|---|---|---|---|
| SVReg | 64.7 | 81.3 | 77.3 | 74.4 ± 8.7 | 75.0 ± 8.6 |
| Slow SVReg | 85.3 | 92.0 | 87.3 | 88.2 ± 3.4 | 87.3 ± 3.8 |
| VICReg | 50.7 | 63.3 | 60.0 | 58.0 ± 6.6 | 55.0 ± 3.6 |

These runs predate `training.reshuffle_each_epoch` and repeated one window order every
epoch.

### Top-down maze rerun with this code

The paper settings, trained for three seeds on the paper's collections and planned
with task seeds 100–102 (50 episodes each), fall within the paper's spread. Planning
used the paper's own tasks: the start state, goal state and goal frame of each
episode, as the paper's planner saved them. The plan configs load them from each
collection's `tasks/` folder (`task_source=file`). The planning env is
`main`'s locked one, which pins MuJoCo 3.3 through Meta-World. The paper planned under
MuJoCo 3.12. The last column re-plans the same checkpoints on the same tasks in an env
synced without the Meta-World extra, which resolves MuJoCo 3.12.

| maze | method | goals | seed 0 | seed 1 | seed 2 | mean ± s.d. | MuJoCo 3.12 | paper (six seeds) |
|---|---|---|---|---|---|---|---|---|
| U-maze | SVReg | easy | 98.7 | 100.0 | 100.0 | 99.6 ± 0.8 | 99.6 ± 0.4 | 99.7 ± 0.4 |
| U-maze | SVReg | hard | 98.7 | 98.7 | 97.3 | 98.2 ± 0.8 | 97.8 ± 0.8 | 96.4 ± 1.3 |
| U-maze | Slow SVReg | easy | 100.0 | 99.3 | 99.3 | 99.6 ± 0.4 | 99.8 ± 0.4 | 99.7 ± 0.4 |
| U-maze | Slow SVReg | hard | 99.3 | 98.0 | 98.0 | 98.4 ± 0.8 | 98.4 ± 0.4 | 98.7 ± 0.7 |
| Medium | SVReg | easy | 98.0 | 96.0 | 98.0 | 97.3 ± 1.2 | 98.7 ± 1.2 | 98.0 ± 1.3 |
| Medium | SVReg | hard | 84.0 | 82.0 | 77.3 | 81.1 ± 3.4 | 78.4 ± 1.4 | 81.3 ± 2.3 |
| Medium | Slow SVReg | easy | 98.7 | 99.3 | 99.3 | 99.1 ± 0.4 | 97.6 ± 1.0 | 97.9 ± 0.8 |
| Medium | Slow SVReg | hard | 82.0 | 80.0 | 85.3 | 82.4 ± 2.7 | 83.6 ± 2.7 | 84.7 ± 2.7 |

The seed columns and their mean were planned under MuJoCo 3.3. Between the two
versions, a training seed's success moves by at most 1.3 points on U-maze and at most
4.0 points on Medium, with no consistent direction (mean change −0.25 over the 24
seeds).

Under MuJoCo 3.3 the planning env renders the paper's goal states to within 0.02 grey
levels (mean absolute difference) of the paper's goal frames, but its contact dynamics
differ: replaying a task's recorded actions from its start state ends 0.05 maze units
(median) from the paper's goal state after 25 steps and 0.2–0.4 after 50 steps.

### Differences from the paper

These configs reproduce the paper's data, model, objective, optimization and planning
settings, with two exceptions.

1. **MuJoCo version.** The paper planned the top-down mazes under MuJoCo 3.12, and
   `main`'s lock pins 3.3 through Meta-World. The rerun above gives both.
2. **SIGReg-BN.** The paper's SIGReg baseline adds a BatchNorm MLP projector to the
   encoder, which `main` does not have, so the paper settings leave this baseline out.
   Its SIGReg term also differs from the shared recipe's: statistics pooled over the
   batch and frames, 256 slices scaled by the latent width and slice seed 20260915,
   against LeWM's per-frame form with 1,024 unscaled slices and seed 0.

## First-person mazes

The configs in `configs/paper/ego_umaze/` and `configs/paper/ego_medium/` train SVReg
and Slow SVReg for the paper's first-person maze table, and
`configs/paper/plan_ego_{umaze,medium}_{easy,hard}.yaml` plan with them.

**Data.** `projects/svreg/collect_pointmaze_ego.sh` collects each maze as one training
trajectory of smooth random driving (seed 0; 5k frames on U-maze, 20k on Medium) and
one 5k-frame validation trajectory (seed 42), and packs the pair into
`$DATASET_DIR/point_maze_ego_{umaze,medium}_unique`. The agent drives a unicycle
(thrust and turn) with a forward camera in a maze of two-unit cells, with unique wall
decals. Each stored frame is five env steps apart and its action holds those five raw
actions ([docs/envs/pointmaze_egocentric.md](../../docs/envs/pointmaze_egocentric.md)).
The collections used for the rerun below are on the Hub, so the collector step can be
skipped: fetch them with `python -m jepa_agent.hub fetch point_maze_ego_medium_unique
--repo jepa-agent/point_maze_ego_medium_unique` (and the same for `point_maze_ego_umaze_unique`),
or set `dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63`
(U-maze: `hf://jepa-agent/point_maze_ego_umaze_unique@331e082a`).

**Model and training.** As for the top-down mazes (BatchNorm `small_resnet`, ViT
predictor, raw actions, batch 32, fp32, 10k steps on U-maze and 20k on Medium), with
model frameskip 1 because the stored frames are already five env steps apart. Both
methods use λ 10, and Slow SVReg uses slow weight 0.1.

**Planning.** CEM with 200 samples, 30 elites and 30 iterations, 20 replans of 5 env
steps, the `all` objective, and actions clamped to ±1. Start and goal poses come from
the validation trajectory (`task_source=pointmaze_recorded`), and the goal frame is
rendered at the recorded pose. Easy goals are 25 env steps ahead with no distance
filter. Hard goals are 50 steps ahead and at least 4 world units (two cells) apart on
U-maze and 6 (three cells) on Medium. Success means ending a replan block within 1
world unit (half a cell) of the goal.

The paper selected the encoder learning rate per goal set, so each method has one
config per goal set. The table lists them with the paper's results, mean ± s.d. over
six training seeds.

| maze | method | goals | encoder lr | paper success (%) |
|---|---|---|---|---|
| U-maze | SVReg | easy | 1e-4 | 98.2 ± 0.8 |
| U-maze | SVReg | hard | 5e-4 | 90.4 ± 1.6 |
| U-maze | Slow SVReg | easy | 1e-4 | 99.7 ± 0.6 |
| U-maze | Slow SVReg | hard | 5e-4 | 95.6 ± 1.4 |
| Medium | SVReg | easy | 1e-4 | 97.0 ± 0.7 |
| Medium | SVReg | hard | 5e-4 | 75.3 ± 5.5 |
| Medium | Slow SVReg | easy | 1e-4 | 99.4 ± 0.5 |
| Medium | Slow SVReg | hard | 5e-4 | 92.9 ± 3.2 |

```bash
MAZES="umaze medium" bash projects/svreg/collect_pointmaze_ego.sh
for s in 0 1 2 3 4 5; do
  python projects/svreg/train.py --config-name=paper/ego_medium/slow_svreg_hard training.seed=$s
done
run=$PWD/outputs/svreg/paper/ego_medium/slow_svreg_hard/seed0  # absolute: the planner changes into hydra.run.dir
for seed in 100 101 102; do
  python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard seed=$seed \
      ckpt_path=$run/checkpoints/model_latest.pt hydra.run.dir=$run/plan_hard/seed$seed
done
```

The collector reproduces the paper's actions and episode lengths exactly; states agree
to float32 rounding across platforms.

### First-person rerun with this code

These configs, trained for three seeds on the paper's own first-person collections
(packed losslessly into LeRobot v3) and planned with task seeds 100–102 (50 episodes
each), fall within the paper's spread:

| maze | method | goals | seed 0 | seed 1 | seed 2 | mean ± s.d. | paper (six seeds) |
|---|---|---|---|---|---|---|---|
| U-maze | SVReg | easy | 98.0 | 96.7 | 98.7 | 97.8 ± 1.0 | 98.2 ± 0.8 |
| U-maze | SVReg | hard | 90.0 | 94.7 | 87.3 | 90.7 ± 3.7 | 90.4 ± 1.6 |
| U-maze | Slow SVReg | easy | 100.0 | 100.0 | 100.0 | 100.0 ± 0.0 | 99.7 ± 0.6 |
| U-maze | Slow SVReg | hard | 98.7 | 93.3 | 96.7 | 96.2 ± 2.7 | 95.6 ± 1.4 |
| Medium | SVReg | easy | 97.3 | 96.0 | 97.3 | 96.9 ± 0.8 | 97.0 ± 0.7 |
| Medium | SVReg | hard | 72.0 | 72.7 | 82.0 | 75.6 ± 5.6 | 75.3 ± 5.5 |
| Medium | Slow SVReg | easy | 99.3 | 98.7 | 98.7 | 98.9 ± 0.4 | 99.4 ± 0.5 |
| Medium | Slow SVReg | hard | 93.3 | 88.7 | 88.7 | 90.2 ± 2.7 | 92.9 ± 3.2 |

### First-person mazes with a warmup-cosine schedule

`configs/cosine/ego_{umaze,medium}/slow_svreg_hard.yaml` match the paper's
Slow SVReg settings for hard goals and change only the learning-rate schedule:
a linear warmup over the first 5% of the steps, then a cosine decay to 10% of
the peak learning rate (`final_fraction: 0.1`), over the paper's step budget
(10k on U-maze, 20k on Medium). A run writes to
`outputs/svreg/cosine/ego_<maze>/slow_svreg_hard/seed<seed>/` and plans with
`configs/paper/plan_ego_<maze>_hard.yaml`.

Three training seeds per schedule, trained and planned on one machine and planned
with task seeds 100–102 (50 episodes each) on hard goals. Constant is the paper
setting; cosine is the config above. Success (%) per training seed, then
mean ± s.d.:

| maze | steps | constant | cosine |
|---|---|---|---|
| U-maze | 10k | 95.3 / 95.3 / 97.3 (96.0 ± 1.2) | 94.7 / 99.3 / 96.0 (96.7 ± 2.4) |
| Medium | 20k | 78.0 / 86.7 / 93.3 (86.0 ± 7.7) | 98.7 / 95.3 / 97.3 (97.1 ± 1.7) |
| U-maze | 40k | 97.3 / 95.3 / 96.7 (96.4 ± 1.0) | 96.0 / 92.7 / 95.3 (94.7 ± 1.8) |
| Medium | 40k | 94.7 / 92.0 / 90.7 (92.4 ± 2.0) | 95.3 / 91.3 / 95.3 (94.0 ± 2.3) |

![Training loss of the 20k-step Medium runs, constant vs warmup-cosine](../../docs/assets/svreg/ego_medium_lr_schedule_loss.png)

The training loss of the 20k-step Medium runs, as window means between the
trainer's logged points (1,000-step marks and epoch ends; per-step losses are
not logged), on a log scale. Dots mark spikes, windows more than twice the
median of the previous ten; stars mark the final checkpoint.

With a constant learning rate, the training loss of the Slow SVReg Medium runs
spikes from time to time, and two of the three 20k-step runs ended inside a spike:
the loss of their last full epoch was 2.2 and 3.8 times the run's lowest, and
they planned worst. Every 20k-step cosine run ended at its lowest full-epoch loss
and planned above the constant run of the same seed (+11.1 ± 8.6 points; three
seeds are too few for a significance claim). On U-maze no run ended in a spike,
and planning shows no clear difference. The constant 40k-step Medium runs kept
spiking until a few epochs before the end but happened to end near their lowest
loss. At 40k steps both schedules reach a higher held-out loss than cosine at the
paper's budget, and the 40k cosine runs plan 3.1 ± 1.0 points below the 20k ones
on every Medium seed, so the cosine configs keep the paper's step budget. The
cosine schedule averages 55% of the peak learning rate over a run, so the
comparison does not separate its shape from a lower learning rate.

## OGBench Cube

`configs/paper/cube/{svreg,slow_svreg}.yaml` train SVReg and Slow SVReg for the
paper's two Cube columns, all goals and goals that move the cube at least 4 cm, and
`configs/paper/plan_cube.yaml` plans with them. One setting per method was selected
for both columns.

| method | λ | slow weight | encoder lr | paper, all (%) | paper, ≥4 cm (%) |
|---|---|---|---|---|---|
| SVReg | 10 | | 1e-4 | 76.9 ± 8.8 | 62.9 ± 13.1 |
| Slow SVReg | 30 | 1/30 | 1e-4 | 89.1 ± 1.6 | 81.9 ± 2.5 |

**Data.** The configs read the paper's own Cube data from the public collection
`hf://jepa-agent/cube_paper80k@77e8f4cf`, so no `$DATASET_DIR` entry is needed. Its
episodes come unchanged from LeWM's `cube_single_expert` collection
(`quentinll/lewm-cube`, MIT), OGBench's scripted expert on `cube-single`, 201 env steps
per episode. The `train` split holds LeWM episodes 0–1999 (80k frames at frameskip 5),
`val` episodes 9000–9124 and `planning` episodes 9000–9999. To rebuild the collection
from the LeWM file:

```bash
python -m jepa_agent.data.lerobot convert ogbench-cube --src cube_single_expert.h5 \
    --out cube_paper80k --workers 32 --license mit \
    --split train=0:2000 --split val=9000:9125 --split planning=9000:10000
```

This collection and the one in [docs/envs/ogbench.md](../../docs/envs/ogbench.md#dataset)
are both converted from the same LeWM file, so their frames, states and actions are
identical episode by episode. They differ in which episodes they hold and how the
configs use them:

| | `cube_paper80k` (paper) | LeWM collection (`dataset=ogbench_cube_single`) |
|---|---|---|
| train episodes | LeWM 0–1999, in file order | a random 90% of all 10k (split seed 42) |
| held-out episodes | `val` 9000–9124, `planning` 9000–9999 | the other 10% as `val` |
| action statistics | train split only, population std; the checkpoint carries them and planning reads them back | train split, `mean_std_guarded`; carried by the checkpoint the same way |
| planning goals | `cube_recorded`: stored state and frame 25 env steps ahead | `task_source=dset` on `val/`, stationary pairs included |

**Model and training.** `small_resnet_gem` (GroupNorm, GeM power initialised at 3)
with latent width 384, the ViT predictor (the gated one for Slow SVReg), and model
frameskip 5 with windows starting at every env step. Frames use the ImageNet mean and
std, and actions are normalized with the training split's mean and std, which the
checkpoint records and planning reads back (a checkpoint from before they were recorded
plans with `+dataset.stats_from=train`). Batch 64, bf16, 50k steps, slice seed 20260909, the paper's sampler and no
validation passes. `svreg_cube.py` holds the loader and the transform.

**Planning.** CEM with 300 samples, 30 elites and 10 iterations, a 25-step horizon
scored on the final predicted latent, 2 replans of 25 env steps, 50 episodes per task
seed, and unbounded actions (OGBench clips them to ±1). The `cube_recorded` task source
draws each start from the `planning` split and takes the stored state and frame 25 env
steps later as the goal, as the paper did. An episode succeeds when the cube comes
within 4 cm of the goal at any env step.

```bash
for s in 0 1 2 3 4 5; do
  python projects/svreg/train.py --config-name=paper/cube/slow_svreg training.seed=$s
done
run=$PWD/outputs/svreg/paper/cube/slow_svreg/seed0  # absolute: the planner changes into hydra.run.dir
for seed in 100 101 102; do
  python projects/svreg/plan.py --config-name=paper/plan_cube seed=$seed \
      ckpt_path=$run/checkpoints/model_latest.pt hydra.run.dir=$run/plan_cem/seed$seed
done
python projects/svreg/svreg_cube.py $run/plan_cem/seed10{0,1,2}  # all and >=4 cm success
```

Each column averages a training seed's three task seeds, then the training seeds. The
≥4 cm column scores only the goals whose cube moves at least 4 cm, about 60% of them.
The paper reported task seeds 42–44 and selected settings on seed 7. With those seeds,
`cube_recorded` draws exactly the paper's start states, goal states and goal frames.

The collection, the model, the objective and the planning protocol match the paper's
runs. Three parts of the code path differ:

1. **Simulator version.** Main's lock pins MuJoCo 3.3 (through Meta-World), and the
   paper's data and runs used MuJoCo 3.12. Under 3.12, `ogbench_cube_single` resets to
   the stored states and steps the stored actions exactly as the paper's environment did.
   Under 3.3, replaying 25 stored actions moves the cube a mean 1.8 mm (at most 8.5 mm)
   away from where the recorded episode put it.
2. **Window order.** Main shuffles the training windows once before the epoch sampler
   draws its permutations, so a training seed sees other batches than in the paper's run.
   The windows and their sampling distribution are the same.
3. **Attention at evaluation.** Main's ViT predictor uses fused attention outside training
   and the paper's used the explicit form. The two agree up to floating-point rounding.

### Cube rerun with this code

These configs, trained for three seeds and planned with task seeds 100–102 (50
episodes each) under the lock's MuJoCo 3.3, fall within the paper's spread. Each cell
gives success on all goals / on goals that move the cube at least 4 cm.

| method | seed 0 | seed 1 | seed 2 | mean ± s.d. | paper (six seeds) |
|---|---|---|---|---|---|
| SVReg | 87.3 / 79.2 | 86.7 / 78.1 | 66.7 / 45.1 | 80.2 ± 11.7 / 67.5 ± 19.4 | 76.9 ± 8.8 / 62.9 ± 13.1 |
| Slow SVReg | 89.3 / 82.6 | 91.3 / 85.8 | 90.7 / 84.6 | 90.4 ± 1.0 / 84.3 ± 1.6 | 89.1 ± 1.6 / 81.9 ± 2.5 |

SVReg varies from seed to seed as in the paper, whose six seeds range from 66.7 to 88.0
on all goals. Its seed 2 plans poorly, like the paper's seeds 3 and 5.

## DM Control Reacher

`configs/paper/reacher/svreg.yaml` trains SVReg for the paper's Reacher-Hard cell
(λ 100, encoder lr 1e-4), and `configs/paper/plan_reacher.yaml` plans with it.

**Data.** The paper's two uniform-random trajectories (train seed 42, val seed 43),
each 5k observed frames five env steps apart, replayed at action repeat 1 into
LeRobot v3. Every raw env step is stored (24,996 per trajectory), and the configs read
the public collection `hf://jepa-agent/dmc_reacher_hard_paper5k@371f9131`, so no
`$DATASET_DIR` entry is needed. The frames were rendered under MuJoCo 3.12, so the
configs set `env.kwargs.floor_texture_anchor=corner`, which draws the same floor
under older MuJoCo versions ([docs/envs/dmc.md](../../docs/envs/dmc.md#reacher-floor)).

**Model and training.** `small_resnet` (BatchNorm) at 128 pixels with an
average-pooled readout (`model.encoder.pool=avg`) and latent width 128, the ViT
predictor, model frameskip 5 and `dataset.window_stride=5`, so windows start only at
observed frames, as in the paper's sampler. Raw actions, batch 32, bf16, 50k steps, the
paper's sampler (`training.reshuffle_each_epoch=true` with `training.drop_last=true`),
and no validation (`training.validate_every_x_epoch=0`, `training.val_batches_per_log=0`),
as in the paper's runs.

**Planning.** CEM with 200 samples, 30 elites and 30 iterations, a 50-step horizon,
20 replans of 5 env steps, the `all` objective, actions clamped to ±1, and 100
episodes per task seed. Goals are 50-step segments of the validation trajectory, and
an episode succeeds when any env step comes within 0.2 radians (wrapped joint
distance) and 0.05 m (fingertip) of the goal pose.

```bash
for s in 0 1 2; do
  python projects/svreg/train.py --config-name=paper/reacher/svreg training.seed=$s
done
run=$PWD/outputs/svreg/paper/reacher/svreg/seed0  # absolute: the planner changes into hydra.run.dir
for seed in 100 101 102; do
  python projects/svreg/plan.py --config-name=paper/plan_reacher seed=$seed \
      ckpt_path=$run/checkpoints/model_latest.pt hydra.run.dir=$run/plan/seed$seed
done
```

### Reacher rerun with this code

Three training seeds, each planned with task seeds 100–102, run under the lock's
MuJoCo 3.3 with the corner floor:

| training seed | task seed 100 | task seed 101 | task seed 102 | mean |
|---|---|---|---|---|
| 0 | 98 | 99 | 100 | 99.0 |
| 1 | 99 | 100 | 100 | 99.7 |
| 2 | 99 | 99 | 100 | 99.3 |
| mean ± s.d. | | | | 99.3 ± 0.3 |
| paper (six seeds) | | | | 98.7 ± 0.9 |

Three differences from the paper's runs remain. The paper's sampler also kept the
last window of each trajectory, which needs one action block fewer (4,997 windows
against 4,996 here). Planning goals start at any raw step of the validation
trajectory, where the paper started them at observed frames. The training batch
sequence differs for the same seed, because the window order is drawn differently.

## Shared recipe

The configs in `configs/shared_recipe/<task>/` train five arms with one setting per
task: encoder learning rate 1e-4 (5e-4 on Medium) and λ 10 for every floor arm.

| arm | objective | predictor |
|---|---|---|
| `sigreg` | LeWM's per-frame SIGReg at 0.09, 1,024 slices | `vit` |
| `vicreg` | per-dimension floor at 10, covariance at 0.4 | `vit` |
| `svreg` | sliced floor at 10, 128 slices | `vit` |
| `slow_svreg` | SVReg + slow last block of 8 at weight 0.1 | `vit_gated` |
| `slow_svreg_id` | Slow SVReg + inverse dynamics at weight 1 | `vit_gated` |

The mazes plan with `paper/plan_umaze` and `paper/plan_medium`. PushT plans with
`shared_recipe/plan_pusht`, which is `paper/plan_pusht` with unbounded CEM actions.

```bash
for task in pusht umaze medium; do
  for arm in sigreg vicreg svreg slow_svreg slow_svreg_id; do
    for s in 0 1 2; do
      python projects/svreg/train.py --config-name=shared_recipe/$task/$arm training.seed=$s
    done
  done
done
```

### Results

CEM planning success (%), per training seed (mean over task seeds 100–102, 150
episodes) and the mean over the three training seeds. The runs used `main`'s
data and sampler.

**PushT**

| arm | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| SIGReg | 19.3 | 43.3 | 61.3 | 41.3 |
| VICReg | 44.7 | 52.0 | 38.0 | 44.9 |
| SVReg | 66.7 | 79.3 | 77.3 | 74.4 |
| Slow SVReg | 89.3 | 82.7 | 80.7 | 84.2 |
| Slow SVReg + inverse dynamics | 92.0 | 94.0 | 90.0 | **92.0** |

**PointMaze U-maze**

| arm | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| SIGReg | 22.0 | 96.0 | 96.7 | 71.6 |
| VICReg | 89.3 | 84.0 | 82.0 | 85.1 |
| SVReg | 96.7 | 96.0 | 92.0 | **94.9** |
| Slow SVReg | 94.7 | 87.3 | 94.0 | 92.0 |
| Slow SVReg + inverse dynamics | 94.0 | 96.0 | 88.0 | 92.7 |

**PointMaze Medium**

| arm | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| SIGReg | 67.3 | 79.3 | 13.3 | 53.3 |
| VICReg | 72.0 | 72.0 | 66.0 | 70.0 |
| SVReg | 84.0 | 78.0 | 82.7 | 81.6 |
| Slow SVReg | 89.3 | 84.7 | 83.3 | 85.8 |
| Slow SVReg + inverse dynamics | 86.0 | 86.7 | 85.3 | **86.0** |

SVReg and Slow SVReg plan better than SIGReg and VICReg on all three tasks. SIGReg
fails on one training seed in each maze (22.0 on U-maze, 13.3 on Medium), while the
SVReg arms vary by at most 13 points across seeds. Slow SVReg gains most over SVReg on
PushT, where the model must keep the block's pose, and inverse dynamics adds another 8
points there. On the mazes the three SVReg arms are within 5 points of each other.

DMC Reacher is left out. Its collection renders differ from the paper's data, so its
numbers do not test the recipe.
