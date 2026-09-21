# Whole-model bf16: cast the model, not just the arithmetic

**Change**: a third setting for the existing precision option — `planner.precision=bf16-full`
casts the world model's parameters to bf16 and casts the planner's inputs with them. Off by
default; training untouched. This extends the autocast option rather than replacing it.

**Result**: more time saved than autocast, and it **roughly halves peak memory where autocast
slightly raises it**. It also recorded the lowest success with the gradient planner
(0.733 → 0.673), which is the expected direction for reduced precision.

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
- **lowest observed success**, with the gradient planner: 0.733 → 0.673 (−0.060). Expected in
  direction for reduced precision — see why below — and reported as measured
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
| success, CEM | 0.920 → 0.913 (−0.007) | 0.920 → **0.927** (+0.007) |
| success, GD | 0.733 → 0.700 (−0.033) | 0.733 → **0.673** (−0.060) |
| s / replan, CEM | 23.30 → 10.77 (−53.8%) | 23.29 → **8.35** (−64.1%) |
| s / replan, GD | 2.88 → 1.30 (−54.9%) | 2.87 → **0.97** (−66.1%) |
| peak memory, CEM | 13.2 → 13.7 GB (**+4.0%**) | 13.2 → **6.7** GB (−49.2%) |
| peak memory, GD | 44.1 → 48.4 GB (**+9.8%**) | 44.1 → **22.1** GB (−49.9%) |
| mutates the shared model | no | **yes, in place** |

- **The two are alternatives, not additions**: settings of one option, and autocast is skipped
  under the full cast because the weights are already bf16
- **The full cast is ahead on time and memory in every cell**, and behind on gradient-planner
  success. The clearest practical difference is not numerical: autocast leaves the model object
  alone, the full cast mutates it

## Why the gradient planner pays and the search planner does not

Both settings cost success with the gradient planner and neither does with the search planner.
That asymmetry follows from what each planner does with the numbers:

- **The search planner only needs an ORDERING.** It scores 200 sampled candidates and keeps the
  best 30, so a rounded score changes the outcome only when the error exceeds the gap between
  candidates at the elite cut — and swapping two near-identical candidates there moves the next
  sampling distribution very little. It is **not fully protected**: a changed elite set feeds all
  ten later rounds. Its unchanged success rate is what says that path is negligible here, not the
  argument
- **The gradient planner consumes the gradient itself.** Reduced precision changes the activations
  the gradient is formed through, so it perturbs the *descent direction*, not just a comparison —
  at each of 100 sequential updates
- **Direction is what matters, not scale.** Adam normalises by its own moment estimates, so a
  uniformly rescaled gradient costs little. What it cannot absorb is a gradient pointing somewhere
  slightly different
- **Where the precision actually goes**, since "bf16 has fewer mantissa bits" is too loose an
  answer: bf16 keeps fp32's exponent range and its *relative* precision is roughly constant, so
  small gradient components are not preferentially lost. The damage comes from gradients formed
  through already-rounded activations and weights, from subtractive cancellation destroying signal
  where two close values are differenced, and from small updates being added to much larger values
- **Why the full cast costs more than autocast**: more of the path the gradient flows through is
  rounded. Autocast converts a chosen set of operations and keeps the rest in fp32; casting the
  parameters rounds the weights too. Whether normalisation layers specifically are implicated is
  **not claimed** — that would need kernel-level verification, which has not been done
- **What is NOT the cause**: the optimised action tensor stays an fp32 leaf, so Adam's moments
  and the parameter update run in fp32 and only a differentiable bf16 copy enters the rollout.
  Optimiser state in bf16 would be the usual suspect and is ruled out by the implementation
- **Not a sign of a broken implementation**: drops of this size are what a 25-step nonlinear
  rollout optimised for 100 steps at this learning rate would be expected to show

A cheap check that would confirm this rather than argue it, not yet run: score identical action
sequences in every mode and record the gradient's cosine similarity and norm ratio against fp32,
alongside the search planner's rank correlation and top-30 overlap on identical candidates.

## Limits

- **Success differences are reported as measured, not as established costs.** 150 episodes per
  cell is too few to separate a few-episode difference from run-to-run variation, and the
  per-episode outcomes needed for a paired comparison are not logged
- **Peak memory is a maximum**, not a mean
- **More work, not less**: with the gradient planner the full cast left more episodes active
  (540 against the control's 492), consistent with its lower success — it is not being credited
  for planning it skipped
- **Closed loop only**; one checkpoint, one environment, one card

## When to use it

| | |
|---|---|
| **Turn it on when** | planning memory is the binding constraint, or throughput is and the search planner is in use — it is the only setting here that reduces the footprint |
| **Leave it off when** | the run is a reported result or a baseline others compare against; or the world model object is shared with anything that expects fp32 weights |
| **Prefer autocast when** | the model must not be mutated |
| **You gain** | 64–66% less planning time; roughly half the peak memory |
| **You pay** | the model is cast in place, and every caller sharing it sees bf16 weights |
| **You may pay** | gradient-planner success: 0.733 → 0.673 here. The search planner showed no cost |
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
