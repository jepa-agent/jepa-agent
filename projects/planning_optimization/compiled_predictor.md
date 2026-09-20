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

## Results

`MPC` allows up to 20 replans with 5 environment steps per executed replan
(`plan_mpc`); episodes retire when they succeed, so fewer may run. `plan-once` is
a single replan with 25 environment steps. Full settings in the reference table below. Success is pooled over three
seeds (150 episodes per cell), with per-seed values shown. The formula was fixed before the results
existed; the values depend on the observed baseline rate.

These are **reference values from an unpaired formula**, not a measure of this
design's sensitivity. The formula — 1.96 and 2.8 standard errors of a difference
of two proportions at n=150 — was fixed before the results; the numbers it
produces depend on the observed baseline rate, so the values themselves were not
knowable in advance and are not predeclared bars.

They are a yardstick only. The comparison is structurally **paired** — a given
seed hands both arms the same episode initialisations — and these runs log no
per-episode outcomes, so the within-pair covariance is unknown. That covariance
is what would set the real sensitivity, and it could make the comparison sharper
than these numbers suggest or weaker. Recording per-episode outcomes is follow-up
work.

| Cell | 1.96 SE | 2.8 SE |
|---|---|---|
| MPC, CEM | 0.061 | 0.088 |
| MPC, GD | 0.100 | 0.143 |
| Plan-once, CEM | 0.104 | 0.148 |
| Plan-once, GD | 0.113 | 0.161 |

**What is reported below is only this: whether each delta's absolute value falls
below its cell's 1.96 SE reference value. That is an arithmetic comparison, not
an inference — not a test, not a statement about this design's sensitivity, and
not a claim of equivalence.**

| Setting | Success: off → on | Per seed (off / on) | s / episode-replan | Peak memory | Why it matters |
|---|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88 → same | 23.29 → 20.97 (**−10.0%**) | 13.2 → 8.9 GB (**−32.8%**) | Best case. Real, but a third of what fused attention gives. |
| MPC, GD | 0.733 → 0.740 (+0.007) | 0.78/0.70/0.72 → 0.74/0.76/0.72 | 2.88 → 2.70 (−6.1%) | 44.1 → 42.1 GB (−4.5%) | Modest. |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → same | 23.30 → 22.25 (−4.5%) | 13.2 → 8.9 GB (**−32.8%**) | One call only, so compilation is barely paid off. |
| Plan-once, GD | 0.533 → 0.527 (−0.007) | 0.58/0.48/0.54 → 0.56/0.48/0.54 | 2.85 → 4.61 (**+61.9% SLOWER**) | 44.1 → 42.1 GB (−4.5%) | The regression. Explained below, but not explained away. |

Every absolute success delta is below its cell's 1.96 SE reference value (0.061 to
0.113) (the 1.96 SE reference values). The **timing** regression in the last row is a different matter: it is
measured, it is large, and the cold/hot analysis below accounts for where it
comes from without making it go away.

Compilation is confirmed to have taken effect in all cells: three pieces of the
model compiled, no fallbacks, no recompilation part-way through.

### First call against settled cost

All four values below are means over the same three seeds as the table above.

| Setting | First call | Settled | Ratio |
|---|---|---|---|
| MPC, GD | 4.75 s | 2.46 s | **1.93x** |
| MPC, CEM | 22.29 s | 20.77 s | 1.07x |
| Plan-once, GD | 4.61 s | — (one replan) | — |
| Plan-once, CEM | 22.25 s | — (one replan) | — |

This is consistent with the plan-once regression being dominated by the one-off
compilation cost. It explains the regression; it does not remove it, and the MPC
cold/hot split cannot be used to argue the plan-once slowdown away.

A plan-once run is exactly one replan, so its whole cost **is** its first call:
4.61 s for GD, which is why that row's first-call and overall figures are the
same number. The nearby 4.75 s is the corresponding first call under MPC — close,
as expected, but a different measurement under a different config and objective,
not the same run. What the pair shows is that MPC allows up to nineteen further
replans to amortise the cost over, while plan-once has none.

Those plan-once rows are **reported rather than withdrawn**: "plan once and stop"
is a real way to use this system, and in that use the 61.9% cost is real.

## Why this is still not adopted

| Against adoption | Detail |
|---|---|
| A better change exists on the same grid | Fused attention gives 32% less time and 69% less memory in the MPC with CEM, against 10% and 33% here. |
| It costs on first use | Roughly twice the normal call **for GD** (1.93x), paid every time a process starts. For CEM the first call is only 1.07x, so this cost is planner-dependent. |
| It adds a build-time dependency | The other changes in this directory do not. |

The isolated numbers are better than the stacked measurement suggested, but not
enough to change the conclusion on their own.

## Reference: exact settings

| Setting | Value |
|---|---|
| Environment / data | PushT, dataset goals |
| Episodes, seeds | 50 episodes per seed; seeds 100, 101 and 102 (150 per cell pooled) |
| Goal horizon | 25 |
| MPC (closed loop) | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| Plan-once (open loop) | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM's released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Accelerated full-precision matrix mode | Off, so this is a true full-precision comparison and not a precision change in disguise |
| Reporting | Off — plotting, decoding and latent saving disabled |

## How to re-run

Run every cell **for each of seeds 100, 101 and 102**, from this checkout and
from `main`, then pool; a single seed reproduces one column only. Add
`planner.compile=true` for the compiled arm and leave it off for the baseline.
Closed loop, one seed shown:

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<.../dinowm_checkpoints/converted/pusht_wm.pt> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  '~planner.action_noise' '~planner.sample_type' '~planner.lr' \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

Repeat the whole command with `seed=101` and `seed=102` for the other two
columns.

The three `~planner.*` deletions are **required** and are easy to miss. `plan_mpc`
carries a GD-shaped planner block inline, so `action_noise`, `sample_type` and
`lr` survive the `planner=cem` group swap and reach `CEMPlanner.__init__`, which
rejects them. Without the deletions the run dies at construction. This is the
command that produced the numbers above; an earlier version of this page omitted
the deletions and did not run.

Open loop: use `--config-name=plan_cem`, and replace the loop settings with
`max_replans=1 agent.n_taken_env_steps=25 objective=last`.

For GD, swap the planner block for
`planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`, and use `--config-name=plan_gd` for open loop.

Separate the first call from the settled cost using the per-call timings the run
records; do not difference process totals across runs, which is how the original
stacked measurement produced a misleading figure.

## Status

**Three seeds, complete.** Seeds 100, 101 and 102, 50 episodes per seed per
setting, one A100 80 GB. The conclusion is unchanged: not adopted.

One thing that still does not follow: the MPC rows' first-call timing is not a
substitute for a plan-once measurement. MPC runs `plan_mpc` with
`objective=staged`, a different config and loop, and produces no plan-once
success rate at all.
