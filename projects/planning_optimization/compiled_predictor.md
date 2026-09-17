# Compiling the world-model predictor

**Change.** The world model's predictor is handed to PyTorch's compiler once, and
the compiled version is used for every planning rollout afterwards. Off by
default. Nothing about the planning protocol changes.

**Status: not adopted.** This write-up records the measurement so the decision
rests on isolated numbers rather than on the stacked experiment that originally
produced it. It is kept for the record, not proposed for merge.

**Why it was re-measured.** The original figures came from four changes applied
together, and a combined result cannot be split back into per-change claims. This
branch was rebuilt to carry this one change against unmodified `main`, and
measured on the same grid as the other three.

## Terms used here

| Term | Plain meaning |
|---|---|
| Search planner | Picks actions by scoring many random candidates and keeping the best. |
| Gradient planner | Picks actions by repeatedly nudging them downhill. |
| Open loop | Plan once, execute the whole plan blind (1 plan, 25 steps). |
| Closed loop | Re-plan after every few steps (20 plans, 5 steps each). |
| First call / settled | Compilation happens during the first planning call. "Settled" is the cost of every call after that. |

## Results

One seed. Every number is a single observation, **not an average over seeds**.

| Setting | Success, off → on | Time per planning call | Peak memory | Why it matters |
|---|---|---|---|---|
| Closed loop, search | 0.92 → 0.92 | 23.3 s → 21.0 s (**10% less**) | 13.2 → 8.9 GB (**33% less**) | Best case. Real, but a third of what the fused-attention change gives. |
| Closed loop, gradient | 0.78 → 0.74 | 2.88 s → 2.70 s (6.5% less) | 44.1 → 42.1 GB (4.5% less) | Modest. The success change is within noise. |
| Open loop, search | 0.68 → 0.68 | 23.3 s → 22.3 s (4.5% less) | 13.2 → 8.9 GB (**33% less**) | One call only, so compilation is barely paid off. |
| Open loop, gradient | 0.58 → 0.56 | 2.84 s → 4.66 s (**64% MORE**) | 44.1 → 42.1 GB (4.5% less) | The one regression, and it is explained below. |

Compilation is confirmed to have taken effect in all four settings: three pieces
of the model were compiled, with no fallbacks and no recompilation part-way
through.

### First call against settled cost

| Setting | First call | Settled | Ratio |
|---|---|---|---|
| Closed loop, gradient | 4.76 s | 2.46 s | **1.9x** |
| Closed loop, search | 22.30 s | 20.77 s | 1.07x |

This is consistent with the open-loop regression being dominated by the one-off
compilation cost. An open-loop run consists of exactly one planning call, so it
measures the first call **and nothing else** — the 4.66 s figure in the table is
the same first call that appears as 4.76 s in the closed-loop row. The regression
is the price of compiling with no later calls to spread it over, not a slower
planner.

Those open-loop rows are **reported rather than withdrawn**: "plan once and stop"
is a real way to use this system, and in that use the cost is real.

## Why this is still not adopted

| Against adoption | Detail |
|---|---|
| A better change exists on the same grid | Fused attention gives 32% less time and 69% less memory in the closed-loop search setting, against 10% and 33% here. |
| It costs on first use | Roughly twice the normal call, paid every time a process starts. |
| It adds a build-time dependency | The other changes in this directory do not. |

The isolated numbers are better than the stacked measurement suggested, but not
enough to change the conclusion on their own.

## Reference: exact settings

| Setting | Value |
|---|---|
| Environment / data | PushT, dataset goals |
| Episodes, seed | 50, seed 100 |
| Goal horizon | 25 |
| Closed loop | 20 planning calls, 5 environment steps each, staged objective |
| Open loop | 1 planning call, 25 environment steps, final-frame objective |
| Search planner | 200 candidates, top 30 kept, 10 rounds, horizon 25 |
| Gradient planner | 100 steps, step size 0.1, Adam with cosine schedule, horizon 25 |
| Hardware | One A100 80 GB |
| Accelerated full-precision matrix mode | Off, so this is a true full-precision comparison and not a precision change in disguise |
| Reporting | Off — plotting, decoding and latent saving disabled |

## How to re-run

From this checkout and from `main`, one run each, then compare. Add
`planner.compile=true` for the compiled arm and leave it off for the baseline.
Closed loop:

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pusht world model> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

Open loop: use `--config-name=plan_cem`, and replace the loop settings with
`max_replans=1 agent.n_taken_env_steps=25 objective=last`.

For the gradient planner, swap the planner block for
`planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`, and use `--config-name=plan_gd` for open loop.

Separate the first call from the settled cost using the per-call timings the run
records; do not difference process totals across runs, which is how the original
stacked measurement produced a misleading figure.

## Status

**Initial results.** One random seed (100), 50 episodes per setting, one
A100 80 GB. A single seed is a first look, not a settled number: identical code
has moved success rate by as much as 0.12 between seeds of this benchmark, so no
success difference above is resolvable.
