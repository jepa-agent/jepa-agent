# AdaJEPA

AdaJEPA adapts a JEPA world model at test time while an MPC planner uses it.
This project trains JEPA world models on PushT and PushObj and evaluates them
with MPC planning, with or without test-time adaptation. The PushObj
shape-shift experiment and its results are in [reproduction.md](reproduction.md).

The paper is Wang, Bounou, LeCun, Ren, *AdaJEPA: An Adaptive Latent World
Model* ([arXiv:2606.32026](https://arxiv.org/abs/2606.32026)).

## Setup

```bash
# every extra except envs-isaaclab, which conflicts with envs-metaworld
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/datasets   # $DATASET_DIR/<dataset>/{train,val}
```

On Slurm, run `source env.sh` and prefix each command below with
`bin/ja submit --`, as described in [docs/cluster.md](../../docs/cluster.md).

## Training

```bash
uv run python projects/adajepa/train.py --config-name=pushobj_gem     # stop-grad only
uv run python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.objective.losses.curv.weight=1e-2                           # + straightening
```

For multi-GPU training, run `uv run accelerate launch projects/adajepa/train.py ...`.
Each ablation is a one-line override, such as `model/encoder=...`,
`model.objective.losses.pred_mse.target=online` or `model/proprio_encoder=none`.
Checkpoints go to `checkpoints/` in the run directory, for example
`outputs/train/pushobj_gem/<timestamp>/checkpoints/`. W&B logging is off until
you set `wandb.mode=online`.

## Planning evaluation

```bash
# ckpt_path must be absolute: the job runs in its own output directory
# AdaJEPA arm on pre-sampled segments (the paper protocol)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval \
    ckpt_path=... segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl

# frozen baseline under the same protocol, batched
uv run python projects/adajepa/plan.py --config-name=pushobj_eval agent=planner \
    ckpt_path=... segments_path=...

# distribution shifts: a sensor corruption, or any env knob
uv run python projects/adajepa/plan.py ... corruption=blur env.kwargs.shape=L
```

Three config groups set the evaluation.

- `agent=adajepa|planner` sets the replan cadence and the test-time adaptation
  settings, `agent.adapt.*`. `pushobj_eval` defaults to `adajepa`.
- `planner=gd|cem` picks the sub-planner. Adaptation works with either.
- `objective=last|all|staged` picks the planning cost.
