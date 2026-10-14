# AdaJEPA

Entry points and configs for training JEPA world models on PushT/PushObj and
evaluating them with MPC planning, with or without test-time adaptation
(AdaJEPA). All logic lives in the `jepa_agent` package; this directory only
composes configs and calls into it.

## Setup

```bash
# envs-metaworld and envs-rope cannot coexist (mujoco pins); drop either.
# This project needs neither, so it matches CI's test environment.
uv sync --all-extras --no-extra envs-rope
export DATASET_DIR=/path/to/datasets   # $DATASET_DIR/<dataset>/{train,val}
```

On SLURM, `source env.sh` and wrap any command below with
`scripts/slurm/submit --` ([docs/cluster.md](../../docs/cluster.md)).

## Training

```bash
uv run python projects/adajepa/train.py --config-name=pushobj_gem     # stop-grad only
uv run python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.objective.losses.curv.weight=1e-2                           # + straightening
```

Multi-GPU: `uv run accelerate launch projects/adajepa/train.py ...`. Ablations
are one-line overrides (`model/encoder=...`,
`model.objective.losses.pred_mse.target=online`, `model/proprio_encoder=none`). Checkpoints land in
`outputs/train/<wandb.name>/checkpoints/`; wandb is config-driven
(`wandb.mode=online` to log).

## Planning evaluation

```bash
# AdaJEPA arm on pre-sampled segments (paper protocol; agent=adajepa is the config default)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval \
    ckpt_path=... segments_path=$DATASET_DIR/pushobj/val_T/meta/jepa_agent/plan_targets.pkl

# frozen baseline under the identical protocol (batched)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval agent=planner \
    ckpt_path=... segments_path=...

# distribution shifts: a sensor-level corruption, or any env knob
uv run python projects/adajepa/plan.py ... corruption=blur env.kwargs.shape=L
```

The agent group (`agent=adajepa|planner`) carries the replan cadence and the
test-time-adaptation block (`agent.adapt.*`); the planner group
(`planner=gd|cem`) and objective group (`objective=last|all|staged`) swap
strategies — adaptation is orthogonal to the planner. The AdaJEPA protocol
runs on an in-process vector env (per-sample adaptation), batched runs on
subprocess workers — the entry point picks automatically.

[reproduction.md](reproduction.md): the full PushObj shape-shift protocol,
config details, and results.
