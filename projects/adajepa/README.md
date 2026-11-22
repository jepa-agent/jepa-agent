# AdaJEPA

AdaJEPA adapts a JEPA world model at test time while an MPC planner uses it. This
project trains JEPA world models on PushT and PushObj, then evaluates them with MPC
planning, with or without test-time adaptation. The logic lives in the `jepa_agent`
package, and this directory only composes configs and calls into it. The PushObj
shape-shift protocol and its results are in [reproduction.md](reproduction.md).

## Setup

```bash
# envs-metaworld and envs-isaaclab cannot coexist (mujoco pins); drop either.
# This project needs neither, so it matches CI's test environment.
uv sync --all-extras --no-extra envs-isaaclab
export DATASET_DIR=/path/to/datasets   # $DATASET_DIR/<dataset>/{train,val}
```

On SLURM, run `source env.sh` and wrap any command below with `bin/ja submit --`, as
described in [docs/cluster.md](../../docs/cluster.md).

## Training

```bash
uv run python projects/adajepa/train.py --config-name=pushobj_gem     # stop-grad only
uv run python projects/adajepa/train.py --config-name=pushobj_gem_straighten \
    model.objective.losses.curv.weight=1e-2                           # + straightening
```

For multi-GPU training, use `uv run accelerate launch projects/adajepa/train.py ...`.
Each ablation is a one-line override, such as `model/encoder=...`,
`model.objective.losses.pred_mse.target=online` or `model/proprio_encoder=none`.
Checkpoints land in `checkpoints/` inside the run directory, for example
`outputs/train/pushobj_gem/<timestamp>/checkpoints/`. W&B logging is set in
the config, and `wandb.mode=online` turns it on.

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

Three config groups set the evaluation.

- The agent group (`agent=adajepa|planner`) carries the replan cadence and the
  test-time adaptation block, `agent.adapt.*`.
- The planner group (`planner=gd|cem`) and the objective group
  (`objective=last|all|staged`) choose the planning strategy. Adaptation works
  with either planner.

The AdaJEPA protocol adapts each sample separately, so it runs on an in-process vector env, while batched runs use subprocess workers. The entry point picks the env type for you.
