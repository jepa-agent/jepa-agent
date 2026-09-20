# Compiling the world-model predictor

**Change**: the world model's predictor is compiled once and the compiled version
is reused for every planning rollout. Off by default.

**Status: not adopted as a default or general optimisation.** Kept as a record so
the decision rests on an isolated three-seed measurement rather than the stacked
experiment that produced the original figures.

**Not the same as worthless.** In MPC with CEM it gives 10% less time and 33% less
memory, which is real. The verdict is against turning it on generally, not a
finding that it never helps — and see the open question at the end.

## Why it is skipped

- **not a universal speed-up**: three cells get faster, one gets **61.9% slower**
- **the best cell is beaten decisively**: 10.0% time and 32.8% memory in MPC/CEM,
  against fused attention's 31.7% and 69.3% on the same grid
- **it costs on first use**: for GD the first compiled call is 1.93x the settled
  compiled cost (4.75 s against 2.46 s) — that ratio is against the compiled
  steady state, not the 2.88 s uncompiled baseline. Paid at every process start.
  For CEM the first call is only 1.07x, so the penalty is planner-dependent
- **it adds a build-time dependency** the other three changes do not
- **success changes are small and mixed** (+0.007 MPC/GD, −0.007 plan-once/GD,
  0.000 elsewhere), so nothing here argues for it on quality either

The isolated numbers are better than the stacked measurement suggested. Still not
enough to adopt by default when fused attention gives better standalone time and
memory on the same grid — though composability between the two is untested.

## Open question, not answered here

Every arm in this grid was measured **alone against `main`**, by design. So
nothing here tests compilation **on top of** fused attention. Fused attention
beats it standalone, but the two act on different things — one replaces a kernel,
the other compiles the graph around it — and whether compilation still pays once
attention is fused is untested. Answering it needs a stacked cell, which this
grid deliberately excludes.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `MPC` allows up to 20
replans with 5 env steps per executed replan; `plan-once` is 1 replan, 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 20.97 (**−10.0%**) | 13.2 → 8.9 GB (**−32.8%**) |
| MPC, GD | 0.733 → 0.740 (+0.007) | 0.78/0.70/0.72 → 0.74/0.76/0.72 | 2.88 → 2.70 (−6.1%) | 44.1 → 42.1 GB (−4.5%) |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.25 (−4.5%) | 13.2 → 8.9 GB (**−32.8%**) |
| Plan-once, GD | 0.533 → 0.527 (−0.007) | 0.58/0.48/0.54 → 0.56/0.48/0.54 | 2.85 → 4.61 (**+61.9% SLOWER**) | 44.1 → 42.1 GB (−4.5%) |

- **compilation did take effect** in every cell: three frames compiled, no
  fallbacks, no recompilation part-way through
- **every absolute success delta is under its reference value**; the **timing**
  regression in the last row is a separate matter and is measured, not noise

## First call against settled cost

Means over the same three seeds.

| Cell | First call | Settled | Ratio |
|---|---|---|---|
| MPC, GD | 4.75 s | 2.46 s | **1.93x** |
| MPC, CEM | 22.29 s | 20.77 s | 1.07x |
| Plan-once, GD | 4.61 s | — (one replan) | — |
| Plan-once, CEM | 22.25 s | — (one replan) | — |

- **a plan-once run is one replan, so its whole cost IS its first call** — 4.61 s
  for GD, which is why its first-call and overall figures match
- the nearby 4.75 s is the corresponding MPC first call: close, as expected, but a
  different measurement under a different config and objective, not the same run
- **MPC allows up to nineteen further replans to amortise that cost; plan-once has
  none.** This explains the regression; it does not remove it, and the MPC cold/hot
  split cannot be used to argue it away
- the plan-once rows are reported rather than withdrawn — "plan once and stop" is
  a real way to use this system, and the 61.9% cost is real in it

## Reference values, and what they are not

- the ± figures come from an **unpaired** two-proportion formula (1.96 SE at n=150):
  0.061 MPC/CEM, 0.100 MPC/GD, 0.104 and 0.113 plan-once
- the **formula** was fixed before the results; its **values** depend on the observed
  baseline rate, so they were not knowable in advance
- the comparison is structurally **paired** — a seed gives both arms the same
  episodes — but no per-episode outcomes are logged, so the within-pair covariance
  is unknown and these values do not describe this design's sensitivity
- an arithmetic yardstick, not a test and not a claim of equivalence

## Setup

| Setting | Value |
|---|---|
| Env / data | PushT, dataset goals |
| Episodes, seeds | 50 per seed; seeds 100, 101, 102 (150 pooled per cell) |
| Goal horizon | 25 |
| MPC | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| Plan-once | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| TF32 matmul | Off, so this is a true full-precision comparison |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run

Run every cell at seeds 100, 101 and 102, from this checkout and from `main`, then
pool. Add `planner.compile=true` for the compiled arm. One seed reproduces one
column only.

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

- **the three `~planner.*` deletions are required**: `plan_mpc` carries a GD-shaped
  planner block, so `action_noise`, `sample_type` and `lr` survive the
  `planner=cem` group swap and reach `CEMPlanner.__init__`, which rejects them
- **plan-once**: `--config-name=plan_cem`, and `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **GD**: `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
  planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
  +planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
  `--config-name=plan_gd` for plan-once
- **separate first call from settled cost** using the per-replan timings the run
  records; do not difference process totals across runs, which is how the original
  stacked measurement produced a misleading figure
