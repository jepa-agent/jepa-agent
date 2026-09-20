# Compiling the world-model predictor

**Change**: the world model's predictor is compiled once and the compiled version
is reused for every planning rollout. Off by default.

**Status: kept as an opt-in option, off by default.** Not a default, because one
cell gets substantially slower and there is a first-use cost — but it earns its
place for the workloads described below.

## When to use it

The payoff depends almost entirely on **how many planning calls one process
makes**, because compilation is paid once and amortised over all of them.

| | |
|---|---|
| **Turn it on when** | closed-loop MPC with many replans, long evaluation sweeps, anything where one process plans many times. The more planning calls, the better it looks |
| **Leave it off when** | **plan-once with GD** — the one cell that regresses, 61.9% slower — and anything latency-sensitive at start-up. Note plan-once with CEM is still 4.5% faster and 32.8% lighter, so "plan-once" alone is not the deciding factor; the planner is |
| **You gain** | 10% less time and **33% less memory** in MPC/CEM; 6% time in MPC/GD |
| **You pay** | a start-up cost: GD's first replan runs at 1.93x the later-replan rate (4.75 vs 2.46 s per active episode-replan, a ratio also affected by the larger first batch); 1.07x for CEM, so it is planner-dependent |
| **Setup cost** | a build-time dependency the other three changes do not need, plus compilation time at first use |

- **the worst case is plan-once with GD: 61.9% slower.** That run is a single
  replan, so it pays the compilation and amortises it over nothing
- **no clear success degradation observed** (+0.007 MPC/GD, −0.007 plan-once/GD,
  0.000 elsewhere). Two cells are nonzero and the reference yardstick does not
  establish equivalence, so this is mainly a throughput decision — not a
  demonstration that quality is untouched
- **fused attention is the better standalone change** — 31.7% time and 69.3%
  memory in MPC/CEM against 10.0% and 32.8% here — which is why this one is not
  the default. Whether the two compose is untested; see the open question below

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

Means over the same three seeds, in **s / active episode-replan** — the same
unit as the results table, not whole-call latency.

| Cell | First replan | Later replans | Ratio |
|---|---|---|---|
| MPC, GD | 4.75 s | 2.46 s | **1.93x** |
| MPC, CEM | 22.29 s | 20.77 s | 1.07x |
| Plan-once, GD | 4.61 s | — (one replan) | — |
| Plan-once, CEM | 22.25 s | — (one replan) | — |

- **the ratio is confounded by batch size, not purely compilation**: the first
  replan plans for all 50 episodes while later ones plan for fewer as episodes
  retire, so 1.93x is an observed cold-versus-later ratio and not a clean measure
  of compilation overhead. The timing caveat below applies to it directly
- **a plan-once run is one replan, so its whole cost IS its first replan** — 4.61
  s for GD, which is why its first and overall figures match
- the nearby 4.75 s is the corresponding MPC first call: close, as expected, but a
  different measurement under a different config and objective, not the same run
- **MPC allows up to nineteen further replans to amortise a start-up cost;
  plan-once has none.** That is the likely account of the regression rather than a
  demonstration of it, since the cold/later comparison above is batch-confounded.
  The regression itself does not depend on that account: **plan-once GD is 61.9%
  slower than plan-once GD on `main`**, and both sides of that comparison are a
  single replan over the same 50 episodes
- the plan-once rows are reported rather than withdrawn — "plan once and stop" is
  a real way to use this system, and the 61.9% cost is real in it

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| MPC, CEM | 78.68 → 78.68 | 44.99 → 40.51 | 0.084 → 0.084 | 13.79 → 10.42 GB |
| MPC, GD | 50.86 → **49.51** | 0.707 → 0.657 | 1.218 → 1.148 | 46.57 → 42.84 GB |
| Plan-once, CEM | 42.71 → 42.71 | 116.5 → 111.2 | 0.170 → 0.170 | 13.79 → 10.41 GB |
| Plan-once, GD | 47.10 → 47.58 | 1.423 → 2.304 | 13.053 → 13.192 | 46.57 → 42.84 GB |

- **CEM matches to the precision shown** on every quality metric; the table is
  rounded, so that is agreement at this resolution rather than exactness. GD moves
  slightly in both directions, within the seed-to-seed spread
- **reserved memory falls with allocated**, so the memory saving is real
- **`s / opt round` shows the regression cleanly**: plan-once/GD rises 1.423 →
  2.304 while every other cell falls
## What the timing metric counts

- **`s / episode-replan` = `t_act_s` summed over replans / `n_active` summed over
  the same replans.** `t_act_s` times `agent.act` and nothing else — the timer
  stops before `episode.step`, so **environment stepping is excluded**
- dividing by `n_active` reports **amortised time per active episode-replan under
  each arm's realised workload**. It normalises exposure — an arm whose episodes
  retire sooner is not credited for the planning it never did — but it does
  **not** make arms with different retirement patterns strictly speed-comparable:
  retirement changes the distribution of batch sizes, and batch size affects GPU
  efficiency and fixed-overhead amortisation. The encode-once batch-shape finding
  shows batch size can even change kernel output. Exact speed attribution would
  need matching `n_active` trajectories, or timings conditioned on batch size
- **it covers almost the whole run anyway**: planning is 98–99.8% of wall time in
  every MPC cell and 85–94% in plan-once. The excluded remainder is recorded as
  `env_and_other_s`
- **caveat**: `time.perf_counter()` does not synchronise the GPU, so CUDA work
  launched inside `agent.act` can land outside the timed region. A synchronised
  wall clock agreed with these figures to within 1.5 percentage points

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
