# AdaJEPA

Entry points and configs for training JEPA world models on PushT/PushObj and
evaluating them with MPC planning, with or without test-time adaptation
(AdaJEPA). All logic lives in the `jepa_agent` package; this directory only
composes configs and calls into it.

## Setup

```bash
uv sync --all-extras
export DATASET_DIR=/path/to/datasets   # $DATASET_DIR/<dataset>/{train,val}
```

On SLURM, `source env.sh` and wrap any command below with
`scripts/torch/container_run.sbatch` ([docs/cluster.md](../../docs/cluster.md)).

## Training

```bash
uv run python projects/adajepa/train.py --config-name=pushobj_gem     # stop-grad only
uv run python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.regularizers.curvature.weight=1e-2                          # + straightening
```

Multi-GPU: `uv run accelerate launch projects/adajepa/train.py ...`. Ablations
are one-line overrides (`model/encoder=...`, `model/target=online`,
`model/proprio_encoder=none`). Checkpoints land in
`outputs/train/<wandb.name>/checkpoints/`; wandb is config-driven
(`wandb.mode=online` to log).

## Planning evaluation

```bash
# AdaJEPA arm on pre-sampled segments (paper protocol)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval planner=adajepa_gd \
    ckpt_path=... segments_path=$DATASET_DIR/pushobj/val_T/plan_targets.pkl

# frozen baseline under the identical protocol (batched)
uv run python projects/adajepa/plan.py --config-name=pushobj_eval planner=adajepa_gd \
    planner._target_=jepa_agent.planning.planners.mpc.MPCPlanner ckpt_path=... segments_path=...

# distribution shifts at the env boundary
uv run python projects/adajepa/plan.py ... 'shift.visual={corruption: blur}' 'shift.shape={shape: L}'
```

The planner group (`planner=gd|cem|mpc_gd|mpc_cem|adajepa_gd|adajepa_cem`) and
objective group (`objective=last|all|staged`) swap strategies — adaptation is
orthogonal to the sub-planner. AdaJEPA planners run on an in-process vector
env (per-sample adaptation), batched planners on subprocess workers — the
entry point picks automatically.

[reproduction.md](reproduction.md): the full PushObj shape-shift protocol,
config details, and results.
