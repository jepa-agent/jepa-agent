# SVReg and Slow SVReg

SVReg trains a JEPA world model end-to-end with online prediction and a sliced
variance floor, which keeps the latents from collapsing without a stop-gradient.
Slow SVReg adds a slow block of latent channels and a gated residual predictor.
This project trains these objectives on PushT, PointMaze, OGBench Cube and DM Control
Reacher and plans with them. The objectives live in the `jepa_agent` package
([docs/design/objectives.md](../../docs/design/objectives.md)), and this directory
only composes configs and calls into it. Settings and results are in
[reproduction.md](reproduction.md).

The paper is Ren, Wang, Hoang, Kuang, LeCun, *The Content–Geometry Tradeoff in World
Models: When JEPA Learns Latent Maps*, technical report AGL-TR-2026-04, 2026,
[doi:10.5281/zenodo.24356797](https://doi.org/10.5281/zenodo.24356797), with a
project page at
[agenticlearning.ai/content-geometry-tradeoff](https://agenticlearning.ai/content-geometry-tradeoff/).

## Configs

The configs come in three sets. The paper's settings are under `configs/paper/`,
opt-in schedule variants under `configs/cosine/`, and a shared-setting comparison
under `configs/shared_recipe/`.

- `configs/paper/` holds the paper's Table 1 settings for SVReg, Slow SVReg and
  VICReg on PushT, U-maze and Medium, one file per task, method and maze goal set,
  with the encoder learning rate and regularization weight selected for that cell. The
  maze settings train on the paper's own collections from the Hub
  ([reproduction.md](reproduction.md#differences-from-the-paper) lists what still
  differs from the paper).
- `configs/paper/ego_umaze/` and `configs/paper/ego_medium/` hold the paper's
  first-person maze settings for SVReg and Slow SVReg, one file per method and goal
  set, with planning configs `configs/paper/plan_ego_<maze>_<easy|hard>.yaml`
  ([reproduction.md](reproduction.md#first-person-mazes)).
- `configs/cosine/ego_umaze/` and `configs/cosine/ego_medium/` hold opt-in
  warmup-cosine variants of the first-person Slow SVReg settings for hard goals
  (`slow_svreg_hard.yaml`): each matches the `paper/ego_*` setting except
  for the learning rate, which warms up linearly over the first 5% of the steps
  and then decays by cosine to 10% of the peak
  ([reproduction.md](reproduction.md#first-person-mazes-with-a-warmup-cosine-schedule)).
- `configs/paper/cube/` holds the paper's OGBench Cube settings for SVReg and Slow
  SVReg, trained on the paper's own Cube data from the Hub, with the planning config
  `configs/paper/plan_cube.yaml` ([reproduction.md](reproduction.md#ogbench-cube)).
- `configs/paper/reacher/` holds the paper's DM Control Reacher setting for SVReg,
  with planning config `configs/paper/plan_reacher.yaml`
  ([reproduction.md](reproduction.md#dm-control-reacher)).
- `configs/shared_recipe/` holds a comparison that trains every objective with one
  shared setting per task. Its results were measured with `main`.

## Setup

```bash
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/data   # pusht_noise/, point_maze/, point_maze_medium/, point_maze_ego_*/
# headless mujoco rendering:
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
```

On SLURM, run `source env.sh`, which sets the mujoco variables. Then wrap the
commands with `bin/ja submit --`, as described in
[docs/cluster.md](../../docs/cluster.md).

## Training

```bash
# paper settings: paper/<pusht|umaze|medium>/<svreg|slow_svreg|vicreg>; easy maze goals use
# paper/umaze/svreg_easy, paper/medium/svreg_easy and paper/medium/slow_svreg_easy
python projects/svreg/train.py --config-name=paper/pusht/slow_svreg training.seed=0
# first-person mazes: paper/ego_<umaze|medium>/<svreg|slow_svreg>_<easy|hard>
python projects/svreg/train.py --config-name=paper/ego_umaze/slow_svreg_hard training.seed=0
# first-person mazes with a warmup-cosine schedule: cosine/ego_<umaze|medium>/slow_svreg_hard
python projects/svreg/train.py --config-name=cosine/ego_medium/slow_svreg_hard training.seed=0
# OGBench Cube: paper/cube/<svreg|slow_svreg>
python projects/svreg/train.py --config-name=paper/cube/slow_svreg training.seed=0
# DM Control Reacher (data from the Hub)
python projects/svreg/train.py --config-name=paper/reacher/svreg training.seed=0
# shared recipe: shared_recipe/<task>/<sigreg|vicreg|svreg|slow_svreg|slow_svreg_id>
python projects/svreg/train.py --config-name=shared_recipe/umaze/svreg training.seed=0
```

A run writes `checkpoints/model_latest.pt` to
`outputs/svreg/<config name>/seed<seed>/`.

## Planning

```bash
# ckpt_path must be absolute: the planner changes into hydra.run.dir
python projects/svreg/plan.py --config-name=paper/plan_pusht seed=100 \
    ckpt_path=$PWD/outputs/svreg/paper/pusht/slow_svreg/seed0/checkpoints/model_latest.pt
python projects/svreg/plan.py --config-name=paper/plan_umaze seed=100 ckpt_path=...
python projects/svreg/plan.py --config-name=paper/plan_medium seed=100 ckpt_path=...
python projects/svreg/plan.py --config-name=paper/plan_umaze_easy seed=100 ckpt_path=...
python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard seed=100 ckpt_path=...
python projects/svreg/plan.py --config-name=paper/plan_cube seed=100 ckpt_path=...
python projects/svreg/plan.py --config-name=paper/plan_reacher seed=100 ckpt_path=...
```

The shared recipe plans the mazes with the same configs and PushT with
`shared_recipe/plan_pusht`, which leaves the CEM actions unbounded.
