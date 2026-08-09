# AdaJEPA

Entry points and configs for training JEPA world models on PushT/PushObj and
evaluating them with MPC planning, with or without test-time adaptation
(AdaJEPA). All logic lives in the `jepa_agent` package; this directory only
composes configs and calls into it.

## Setup

```bash
uv sync --all-extras
export DATASET_DIR=/path/to/datasets   # expects $DATASET_DIR/pusht_noise/{train,val}
```

## Training

```bash
# single GPU / CPU
uv run python projects/adajepa/train.py

# multi-GPU (DDP is handled entirely by accelerate)
uv run accelerate launch projects/adajepa/train.py

# ablations are one-line overrides
uv run python projects/adajepa/train.py model/encoder=resnet_spatial model/target=online
uv run python projects/adajepa/train.py model/proprio_encoder=none
uv run python projects/adajepa/train.py \
    'model/regularizer@model.regularizers.vicreg=vicreg' \
    'model.regularizers.vicreg.std_coeff=25'
```

Runs write to `outputs/train/...` (checkpoints in `checkpoints/`, sample grids,
rollout plots). wandb is config-driven: set `wandb.mode=online` to log
(`wandb.project`/`wandb.entity` come from the config, never from code).

## Planning evaluation

```bash
# frozen model, MPC with GD sub-planner, goals replayed from the val dataset
uv run python projects/adajepa/plan.py ckpt_path=/path/checkpoints/model_final.pt

# AdaJEPA arm (test-time adaptation) on pre-sampled eval segments
uv run python projects/adajepa/plan.py --config-name=adajepa \
    ckpt_path=... segments_path=/path/pushobj_eval/val_T/segments.pkl

# frozen baseline under the identical protocol
uv run python projects/adajepa/plan.py --config-name=adajepa \
    ckpt_path=... segments_path=... planner.adapt.lr=0 planner.adapt.steps=0

# distribution shifts at the env boundary
uv run python projects/adajepa/plan.py ... 'shift.visual={corruption: blur}'
uv run python projects/adajepa/plan.py ... 'shift.shape={shape: L}'
uv run python projects/adajepa/plan.py ... 'env_kwargs_override={color: Red}'
```

The planner group (`planner=gd|cem|mpc_gd|mpc_cem|adajepa_gd|adajepa_cem`) and
objective group (`objective=last|all|staged`) swap strategies — adaptation is
orthogonal to the sub-planner, so `adajepa_gd`/`adajepa_cem` differ only in the
`sub_planner` node. AdaJEPA planners run on an in-process vector env
(per-sample adaptation), batched planners on subprocess workers — the entry
point picks automatically.
