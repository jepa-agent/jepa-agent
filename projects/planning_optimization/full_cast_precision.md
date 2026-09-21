# Whole-model bf16: cast the model, not just the arithmetic

**Change**: a third setting for the existing precision option — `planner.precision=bf16-full`
casts the world model's parameters to bf16 and casts the planner's inputs with them. Off by
default; training untouched. This extends the autocast option rather than replacing it.

**Result**: more time saved than autocast, and it **roughly halves peak memory where autocast
slightly raises it**. It also recorded the **lowest observed success rate** with the gradient
planner — but see the limits below: this study cannot tell the two settings apart on success.

> **Built on the autocast branch.** This branch is the autocast branch plus one commit. The
> comparisons below are against **this same checkout at `precision=fp32`**, so they isolate the
> cast rather than the branch.

## Why casting the model might do something autocast cannot

**The measurements are solid; the explanation below is a hypothesis and is labelled as one.**

- **measured on the real checkpoint at batch 8**: fp32 0.372 GB, autocast 0.386 GB, full cast
  0.252 GB. Autocast raises the footprint and the full cast reverses that. This part is observed
- **the hypothesis**: autocast converts a chosen set of operations and leaves others in fp32, so
  converted values can end up held alongside the fp32 values they came from, while casting the
  parameters can reduce storage for some of those activations
- **what would be needed to call it established**: autocast's operation coverage is
  operation-specific rather than a clean "matmuls only" split, and a peak-memory *maximum* cannot
  show which retained tensors caused it. Confirming the mechanism needs allocation profiling,
  which has not been done
- **it is a different trade, not a better default**: more of the computation runs at reduced
  precision, so more precision is lost. That is why it is a separate opt-in

## Caveats — read before switching it on

- **it mutates the model in place.** `Module.to()` is in-place, so the planner takes ownership of
  the world model's dtype and **any caller sharing that object sees bf16 weights**. There is no
  per-planner scoping and no fp32 copy is kept — keeping one would defeat the saving. Autocast,
  by contrast, is a context manager that leaves the model alone
- **the model cast alone crashes**: the observation pipeline still produces fp32, so inputs must
  be cast too. The input cast is gated on whether the model was *actually* cast, not on the
  precision string — gating on the string would cast inputs off-CUDA while the model stayed fp32,
  which is the dtype-mismatch crash itself
- **only floating tensors are cast**: the observation dictionary can carry integer indices and
  boolean masks, and casting those corrupts them
- **lowest observed success**, with the gradient planner: −0.060 against its control. See the
  limits below — this is an observation, not an established cost, and the study cannot separate
  this setting from autocast on success
- **closed loop only**: no plan-once cells were run for this setting
- **untested at other scales**: one checkpoint, one environment, one card

## Results

Against **this checkout at `precision=fp32`**, seeds 100/101/102, 50 episodes each (150 pooled
per cell). Up to 20 replans, 5 environment steps per executed replan, goal horizon 25.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.927 (+0.007) | 0.88/0.92/0.96 → 0.88/0.94/0.96 | 23.29 → 8.35 (**−64.1%**) | 13.2 → 6.7 GB (**−49.2%**) |
| MPC, GD | 0.733 → 0.673 (**−0.060**) | 0.70/0.72/0.78 → 0.66/0.68/0.68 | 2.87 → 0.97 (**−66.1%**) | 44.1 → 22.1 GB (**−49.9%**) |

### Against autocast, the other setting of the same option

| | autocast (`bf16`) | full cast (`bf16-full`) |
|---|---|---|
| time saved, CEM | −53.8% | **−64.1%** |
| time saved, GD | −54.9% | **−66.1%** |
| peak memory, CEM | **+4.0%** (rises) | **−49.2%** |
| peak memory, GD | **+9.8%** (rises) | **−49.9%** |
| success, CEM | −0.007 | +0.007 |
| success, GD | −0.033 | −0.060 |
| touches the shared model object | no | **yes, in place** |

- **the two are alternatives, not additions**: they are settings of one option and cannot be
  combined. Autocast is skipped entirely under the full cast, since the weights are already bf16
- **on the measured axes the full cast is ahead on time and memory in every cell**. It recorded
  lower gradient-planner success, but the head-to-head difference of 0.027 is well inside the
  reference spread, so the two settings are **not distinguishable on success** by this study
- **the real distinction is not numerical**: autocast leaves the model object alone, the full cast
  mutates it. That difference is certain, where the success difference is not

## What these numbers do and do not establish

- **the time and memory results are solid**: savings of 64–66% and 49–50% sit far outside any
  measured run-to-run variation, and the fp32 control agrees with the baseline to within rounding
  and run-to-run variation
- **the success figures are descriptive only.** An unpaired two-proportion yardstick at 150
  episodes is roughly **±0.10**, and both the −0.060 and the +0.007 sit inside it
- **three seeds is too few to infer from**, even though the gradient-planner differences are
  consistently negative across all three
- **the design is paired on seeds** — a seed gives both settings the same episodes — but
  per-episode outcomes are not logged, so no paired test can be run on what exists. Getting a real
  answer on the success cost needs per-episode logging and more seeds, not a re-reading of these
- **peak memory is a maximum**, so the halving is an observation without a confidence statement
- **more work, not less**: with the gradient planner the full cast left more episodes active
  (540 against the control's 492), consistent with its lower success. It is not being credited
  for planning it skipped

## When to use it

| | |
|---|---|
| **Turn it on when** | planning memory is the binding constraint, or throughput is and the search planner is in use — it is the only setting here that reduces the footprint |
| **Leave it off when** | the run is a reported result or a baseline others compare against; or the world model object is shared with anything that expects fp32 weights |
| **Prefer autocast when** | the model must not be mutated — the one *established* reason here to prefer it, since the time and memory differences favour the full cast |
| **You gain** | 64–66% less planning time; roughly half the peak memory |
| **You pay** | the model is cast in place, and every caller sharing it sees bf16 weights |
| **Uncertain outcome** | success rate — this setting recorded the lowest observed, but the study cannot distinguish the settings on it |
| **Setup cost** | none — one config value, no build step, no first-call penalty |

## Setup

| Setting | Value |
|---|---|
| Env / data | PushT, dataset goals |
| Episodes, seeds | 50 per seed; seeds 100, 101, 102 (150 pooled per cell) |
| Goal horizon | 25 |
| MPC | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Commits compared | `1921777` at `precision=fp32` against the same commit at `precision=bf16-full` — the same checkout, so no code difference is in the comparison |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| TF32 matmul | Off, so the control is true full precision |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run

Both columns come from this checkout; only the precision value changes.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<.../dinowm_checkpoints/converted/pusht_wm.pt> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  '~planner.action_noise' '~planner.sample_type' '~planner.lr' \
  planner.precision=bf16-full \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

- **for the control column**: `planner.precision=fp32`, everything else identical
- **the three `~planner.*` deletions are required**: `plan_mpc` carries a GD-shaped planner
  block, so `action_noise`, `sample_type` and `lr` survive the `planner=cem` group swap and reach
  `CEMPlanner.__init__`, which rejects them
- **GD**: `planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
  planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
  +planner.use_cosine_scheduler=true`
