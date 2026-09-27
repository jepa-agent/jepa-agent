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
| **Turn it on when** | closed loop with many replans, long evaluation sweeps, anything where one process plans many times. The more planning calls, the better it looks |
| **Leave it off when** | **open loop with GD** — the one cell that regresses, 61.9% slower — and anything latency-sensitive at start-up. Note open loop with CEM is still 4.5% faster and 32.8% lighter, so "open loop" alone is not the deciding factor; the planner is |
| **You gain** | 10% less time and **33% less memory** in closed loop + CEM; 6% time in closed loop + GD |
| **You pay** | a start-up cost: GD's first replan runs at 1.93x the later-replan rate (4.75 vs 2.46 s per active episode-replan, a ratio also affected by the larger first batch); 1.07x for CEM, so it is planner-dependent |
| **Setup cost** | a build-time dependency the other three changes do not need, plus compilation time at first use |

- **the worst case is open loop with GD: 61.9% slower.** That run is a single
  replan, so it pays the compilation and amortises it over nothing
- **no clear success degradation observed** (+0.007 closed loop + GD, −0.007 open loop/GD,
  0.000 elsewhere). Two cells are nonzero and the reference yardstick does not
  establish equivalence, so this is mainly a throughput decision — not a
  demonstration that quality is untouched
- **off by default**: the gain is real but modest, and the first call is expensive
  enough that short runs lose more than they save

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `closed loop` allows up to 20
replans with 5 env steps per executed replan; `open loop` is 1 replan, 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 20.97 (**−10.0%**) | 13.2 → 8.9 GB (**−32.8%**) |
| closed loop, GD | 0.733 → 0.740 (+0.007) | 0.78/0.70/0.72 → 0.74/0.76/0.72 | 2.88 → 2.70 (−6.1%) | 44.1 → 42.1 GB (−4.5%) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.25 (−4.5%) | 13.2 → 8.9 GB (**−32.8%**) |
| open loop, GD | 0.533 → 0.527 (−0.007) | 0.58/0.48/0.54 → 0.56/0.48/0.54 | 2.85 → 4.61 (**+61.9% SLOWER**) | 44.1 → 42.1 GB (−4.5%) |

- **compilation did take effect** in every cell: three frames compiled, no
  fallbacks, no recompilation part-way through

### Checked against the same branch with the flag off

The `off` column above comes from `main`. Running this branch at `planner.compile=false`
instead gives the same numbers, so the deltas are the flag's and not the branch's:

| | CEM | GD |
|---|---|---|
| success | 0.920 vs 0.920 | 0.733 vs 0.733 |
| s / episode-replan | 23.29 vs 23.27 | 2.88 vs 2.88 |
| peak memory | 13.2 vs 13.2 GB | 44.1 vs 44.1 GB |

- **scope**: the control ran **closed-loop only**, so the two open loop rows still rest on the
  `main` comparison
- **every absolute success delta is under its reference value**; the **timing**
  regression in the last row is a separate matter and is measured, not noise

![compiled predictor, patch encoder](assets/patch_compile.png)

*The table above, plotted: seconds per episode-replan on a log scale, peak memory, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
compiled predictor. The success panel is descriptive; three seeds do not
support reading a few points as a result.*

## The same change on the pooled encoder

Second model, 1 token per frame against 196. Protocol, floor, caveats and the
definition of "baseline" in this section -- which is the unchanged pooled arm,
not `main` -- and how to re-run: `measurement_protocol.md`. This row compares the
baseline against the compiled predictor at commit `6edafa73`, the same commit for both, with
`planner.compile=true`. 3 seeds, A100.

![compiled predictor against baseline](assets/pooled_compile.png)

*The table above, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against compiled predictor, for all four cells. Dots on the
success panel are the three individual seeds: that panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | end to end off → on | speed | excluding first replan | speed | first replan / settled |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3795 | 0.95x | 1.3041 → 1.2960 | 1.01x | 1.89x |
| closed loop, GD | 0.1664 → 0.2560 | 0.65x | 0.1680 → **0.1043** | **1.61x** | **19.6x** |
| open loop, CEM | 1.3387 → 2.4245 | 0.55x | one replan | — | — |
| open loop, GD | 0.1282 → **1.9952** | **0.06x** | one replan | — | — |

Peak memory and success unchanged on every cell: 1.070 / 0.509 GB, success identical to
baseline in all four.

- **both columns, for different questions**: end to end is what a fresh process pays and is the adoption figure; excluding the first replan is settled behaviour
- **quoting only one misleads**: the second alone hides the cost, the first alone hides that closed loop + GD is 1.61x once compilation is paid for
- **open loop has nothing to amortise**: one replan, consistent with the 0.06x. On these four cells it is the configuration to leave this off for, the operational call the patch measurements also reached
- **memory**: no change observed on any pooled cell, against a patch result of roughly a third less in the CEM cells

### Corroboration from the instrumented pass

A separate untimed run on an instrumented branch measured the per-round cost. It is
single-seed and uncontrolled, so it corroborates the table above and cannot revise it.
These values are descriptive: do not use them to compare changes or to revise the
controlled timing result.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.95x | 0.92x |
| closed loop, GD | 0.65x | 0.42x |
| open loop, CEM | 0.55x | 0.45x |
| open loop, GD | 0.06x | 0.06x |

## First call against settled cost

Means over the same three seeds, in **s / active episode-replan** — the same
unit as the results table, not whole-call latency.

| Cell | First replan | Later replans | Ratio |
|---|---|---|---|
| closed loop, GD | 4.75 s | 2.46 s | **1.93x** |
| closed loop, CEM | 22.29 s | 20.77 s | 1.07x |
| open loop, GD | 4.61 s | — (one replan) | — |
| open loop, CEM | 22.25 s | — (one replan) | — |

- **the ratio is confounded by batch size, not purely compilation**: the first
  replan plans for all 50 episodes while later ones plan for fewer as episodes
  retire, so 1.93x is an observed cold-versus-later ratio and not a clean measure
  of compilation overhead. The timing caveat below applies to it directly
- **a open loop run is one replan, so its whole cost IS its first replan** — 4.61
  s for GD, which is why its first and overall figures match
- the nearby 4.75 s is the corresponding closed loop first call: close, as expected, but a
  different measurement under a different config and objective, not the same run
- **closed loop allows up to nineteen further replans to amortise a start-up cost;
  open loop has none.** That is the likely account of the regression rather than a
  demonstration of it, since the cold/later comparison above is batch-confounded.
  The regression itself does not depend on that account: **open loop GD is 61.9%
  slower than open loop GD on `main`**, and both sides of that comparison are a
  single replan over the same 50 episodes
- the open loop rows are reported rather than withdrawn — "plan once and stop" is
  a real way to use this system, and the 61.9% cost is real in it

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 40.51 | 0.084 → 0.084 | 13.79 → 10.42 GB |
| closed loop, GD | 50.86 → **49.51** | 0.707 → 0.657 | 1.218 → 1.148 | 46.57 → 42.84 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 111.2 | 0.170 → 0.170 | 13.79 → 10.41 GB |
| open loop, GD | 47.10 → 47.58 | 1.423 → 2.304 | 13.053 → 13.192 | 46.57 → 42.84 GB |

- **CEM matches to the precision shown** on every quality metric; the table is
  rounded, so that is agreement at this resolution rather than exactness. GD moves
  slightly in both directions, within the seed-to-seed spread
- **reserved memory falls with allocated**, so the memory saving is real
- **`s / opt round` shows the regression cleanly**: open loop/GD rises 1.423 →
  2.304 while every other cell falls
### How stable are the timings?

Two different quantities, kept apart because they answer different questions.

**Re-run agreement** — the same arm, loop, planner, precision and seed, run again
as a separate job on a different node. Six such pairs exist across the grid.

| | |
|---|---|
| Largest observed difference in `s / episode-replan` | **0.089%** (median 0.047%) over 6 pairs |
| How the pairs were chosen | matched first on recorded metadata — arm, loop, planner, precision, seed, post-objective-fix job set — then **filtered to those whose outputs came out bit-identical** |
| Why that matters | that second filter is a **selection**, so this figure is optimistic: any pair that diverged for any reason was dropped. It is the largest difference among six surviving CEM pairs, not a bound; further re-runs could exceed it |
| Coverage | all six are CEM cells. GD re-run agreement is **not measured at all**, and GD's cross-seed spread is wider, so it may well be worse |

**Cross-seed consistency** — the three seeds are three different workloads, so the
spread below mixes workload variation with timing noise. It is not repeatability.

| Cell | off, per seed | on, per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 20.976/21.003/20.934 | 0.1% / 0.2% | −10.0% |
| closed loop, GD | 2.882/2.874/2.870 | 2.695/2.689/2.713 | 0.2% / 0.5% | −6.1% |
| open loop, CEM | 23.313/23.295/23.292 | 22.264/22.242/22.236 | 0.0% / 0.1% | −4.5% |
| open loop, GD | 2.835/2.853/2.849 | 4.659/4.670/4.495 | 0.3% / 2.1% | **+61.9%** |

- **the large effects are clear**: the 61.9% regression and the 10.0% closed loop + CEM gain
  both sit far above any dispersion measured
- **the smaller gains are directionally clear but less tightly bounded**: 4.5% and
  6.1% against the 0.089% largest observed difference among six CEM pairs, a
  selected maximum, with GD re-run agreement unmeasured

- **separately**: the synchronised-clock cross-check differed from these figures
  by up to 1.5 percentage points. Its direction was not shown to be systematic, so
  treat it as a potential measurement error of that size sitting on top of the
  dispersion above — it matters most for the smallest gains

## What the timing metric counts

- **`s / episode-replan` = `t_act_s` summed over replans / `n_active` summed over
  the same replans.** `t_act_s` times `agent.act` and nothing else — the timer
  stops before `episode.step`, so **environment stepping is excluded**
- dividing by `n_active` reports **amortised time per active episode-replan under
  each arm's realised workload**. It normalises exposure — an arm whose episodes
  retire sooner is not credited for the planning it never did — but it does
  **not** make arms with different retirement patterns strictly speed-comparable:
  retirement changes the distribution of batch sizes, and batch size affects GPU
  efficiency and fixed-overhead amortisation. Batch size can even change
  kernel output. Exact speed attribution would
  need matching `n_active` trajectories, or timings conditioned on batch size
- **it covers almost the whole run anyway**: planning is 98–99.8% of wall time in
  every closed loop cell and 85–94% in open loop. The excluded remainder is recorded as
  `env_and_other_s`
- **caveat**: `time.perf_counter()` does not synchronise the GPU, so CUDA work
  launched inside `agent.act` can land outside the timed region. A synchronised
  wall clock agreed with these figures to within 1.5 percentage points

## Reference values, and what they are not

- the ± figures come from an **unpaired** two-proportion formula (1.96 SE at n=150):
  0.061 closed loop + CEM, 0.100 closed loop + GD, 0.104 and 0.113 open loop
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
| closed loop | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| open loop | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Commits compared | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) (`main`; every bare `main` in this document is that commit) against [`c47b29d`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c47b29d4f53d7d018c85714802417f4a02ee4e4b) — *Opt-in torch.compile of the predictor, isolated*. Later commits on this branch are documentation only, verified: nothing under `src/` differs between that commit and the branch head |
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
- **open loop**: `--config-name=plan_cem`, and `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **GD**: `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
  planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
  +planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
  `--config-name=plan_gd` for open loop
- **separate first call from settled cost** using the per-replan timings the run
  records; differencing whole-process totals across runs does not measure this
