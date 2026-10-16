# Compiled predictor

The planner can compile the world model's predictor once with `torch.compile` and
reuse the compiled version for every planning rollout. The option is off by default,
and you turn it on with `planner.compile=true`.

It stays opt-in because one cell gets much slower and the first call has a cost.
Open loop with GD is 61.9% slower, because a single replan pays for compilation and
has nothing to amortise it over. In closed loop the option pays off, with 10% less
time and 33% less memory for CEM.

## Recommended workloads

The payoff depends almost entirely on **how many planning calls one process makes**.
Compilation is paid once and amortised over all of them.

| | |
|---|---|
| **Turn it on when** | closed loop with many replans, long evaluation sweeps, anything where one process plans many times. The more planning calls, the better it looks |
| **Leave it off when** | **open loop with GD** — the one cell that regresses, 61.9% slower — and anything latency-sensitive at start-up. Note open loop with CEM is still 4.5% faster and 32.8% lighter, so "open loop" alone is not the deciding factor; the planner is |
| **You gain** | 10% less time and **33% less memory** in closed loop + CEM; 6% time in closed loop + GD |
| **You pay** | a start-up cost: GD's first replan runs at 1.93x the later-replan rate (4.75 vs 2.46 s per active episode-replan, a ratio also affected by the larger first batch); 1.07x for CEM, so it is planner-dependent |
| **Setup cost** | a build-time dependency the other three changes do not need, plus compilation time at first use |

No clear degradation in success was observed. Success moves by +0.007 in closed loop
with GD and by −0.007 in open loop with GD, and by 0.000 elsewhere. Two cells are
nonzero, and the reference yardstick does not establish equivalence. Treat the option
as a throughput decision, not as a demonstration that quality is untouched.

The option is off by default because the gain is real but modest. The first call is
expensive enough that short runs lose more than they save.

## Patch-encoder results

Each cell runs seeds 100, 101 and 102 with 50 episodes each, so 150 episodes are
pooled per cell. Closed loop allows up to 20 replans with 5 env steps per executed
replan. Open loop is 1 replan of 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 20.97 (**−10.0%**) | 13.2 → 8.9 GB (**−32.8%**) |
| closed loop, GD | 0.733 → 0.740 (+0.007) | 0.78/0.70/0.72 → 0.74/0.76/0.72 | 2.88 → 2.70 (−6.1%) | 44.1 → 42.1 GB (−4.5%) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.25 (−4.5%) | 13.2 → 8.9 GB (**−32.8%**) |
| open loop, GD | 0.533 → 0.527 (−0.007) | 0.58/0.48/0.54 → 0.56/0.48/0.54 | 2.85 → 4.61 (**+61.9% SLOWER**) | 44.1 → 42.1 GB (−4.5%) |

Compilation took effect in every cell. Three frames were compiled, with no fallbacks
and no recompilation part-way through a run.

### Same-branch check with the flag off

The `off` column above comes from `main`. Running the compiled-predictor commit with
`planner.compile=false` gives the same numbers, so the deltas come from the flag and
not from other code differences.

| | CEM | GD |
|---|---|---|
| success | 0.920 vs 0.920 | 0.733 vs 0.733 |
| s / episode-replan | 23.29 vs 23.27 | 2.88 vs 2.88 |
| peak memory | 13.2 vs 13.2 GB | 44.1 vs 44.1 GB |

This control ran **closed loop only**, so the two open-loop rows still rest on the
comparison with `main`. Every absolute success delta is under its reference value.
The timing regression in the last row of the results table is a separate matter, and
it is measured, not noise.

![compiled predictor, patch encoder](assets/patch_compile.png)

*The results table, plotted: seconds per episode-replan on a log scale, peak memory, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
compiled predictor. The success panel is descriptive, and three seeds do not support
reading a few points as a result.*

## Pooled-encoder results

This section uses a second model, which encodes each frame as 1 token instead of 196.
Here "baseline" means the unchanged pooled arm, not `main`.
[measurement_protocol.md](measurement_protocol.md) gives the protocol, the noise
floor, the caveats and the re-run commands. The comparison is the baseline against the
compiled predictor with `planner.compile=true`, both at commit `6edafa73`. Each cell
is 3 seeds on an A100.

![compiled predictor against baseline](assets/pooled_compile.png)

*The table below, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against compiled predictor, for all four cells. Dots on
the success panel are the three individual seeds. That panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | end to end off → on | speed | excluding first replan | speed | first replan / settled |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3795 | 0.95x | 1.3041 → 1.2960 | 1.01x | 1.89x |
| closed loop, GD | 0.1664 → 0.2560 | 0.65x | 0.1680 → **0.1043** | **1.61x** | **19.6x** |
| open loop, CEM | 1.3387 → 2.4245 | 0.55x | one replan | — | — |
| open loop, GD | 0.1282 → **1.9952** | **0.06x** | one replan | — | — |

Peak memory and success are unchanged in every cell. Peak memory stays at 1.070 GB for
CEM and 0.509 GB for GD, and success is identical to the baseline in all four cells.
The patch encoder, by contrast, used roughly a third less memory in the CEM cells.

The two speed columns answer different questions. The end-to-end column is what a
fresh process pays, and it is the figure for deciding whether to adopt the option. The
column that excludes the first replan shows settled behaviour. Quoting only one of
them misleads. The settled column alone hides the cost, and the end-to-end column
alone hides that closed loop with GD runs at 1.61x once compilation is paid for.

Open loop has nothing to amortise, since it plans once, which is consistent with the
0.06x. On these four cells it is the configuration to leave the option off for. The
patch measurements reached the same conclusion.

### Instrumented pass

A separate untimed run on an instrumented branch measured the cost of each
optimisation round. It is single-seed and has no control, so it corroborates the table
above and cannot revise it. Do not use these values to compare changes.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.95x | 0.92x |
| closed loop, GD | 0.65x | 0.42x |
| open loop, CEM | 0.55x | 0.45x |
| open loop, GD | 0.06x | 0.06x |

## First-call and settled cost

The table gives means over the same three seeds, in **s / active episode-replan**.
That is the unit of the results table, not the latency of a whole call.

| Cell | First replan | Later replans | Ratio |
|---|---|---|---|
| closed loop, GD | 4.75 s | 2.46 s | **1.93x** |
| closed loop, CEM | 22.29 s | 20.77 s | 1.07x |
| open loop, GD | 4.61 s | — (one replan) | — |
| open loop, CEM | 22.25 s | — (one replan) | — |

The ratio mixes compilation with batch size. The first replan plans for all 50
episodes, and later replans plan for fewer as episodes retire. So 1.93x is an
observed ratio of the cold call to later calls, not a clean measure of compilation
overhead. The timing caveats in [measurement_protocol.md](measurement_protocol.md)
apply to it directly.

An open-loop run is one replan, so its whole cost is its first replan. That is 4.61 s
for GD, which is why its first-replan and overall figures match. The nearby 4.75 s is
the first call in closed loop. The two are close, as expected, but they come from
different runs with a different config and objective.

### Open-loop regression

Closed loop allows up to nineteen further replans to amortise a start-up cost, and open
loop allows none. That is the likely account of the regression, but not a
demonstration of it, because the comparison of cold and later calls is confounded by
batch size. The regression itself does not depend on that account. **Open loop with GD
is 61.9% slower than open loop with GD on `main`**, and both sides of that comparison
are a single replan over the same 50 episodes.

The open-loop rows stay in the results. Planning once and stopping is a real way to
use this system, and the 61.9% cost is real there.

## Other logged metrics

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 40.51 | 0.084 → 0.084 | 13.79 → 10.42 GB |
| closed loop, GD | 50.86 → **49.51** | 0.707 → 0.657 | 1.218 → 1.148 | 46.57 → 42.84 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 111.2 | 0.170 → 0.170 | 13.79 → 10.41 GB |
| open loop, GD | 47.10 → 47.58 | 1.423 → 2.304 | 13.053 → 13.192 | 46.57 → 42.84 GB |

CEM matches to the precision shown on every quality metric. The table is rounded, so
this is agreement at that resolution, not exactness. GD moves slightly in both
directions, within the spread between seeds. Reserved memory falls with allocated
memory, so the memory saving is real. The time per optimisation round shows the
regression clearly. It rises from 1.423 to 2.304 in open loop with GD and falls in
every other cell.

### Timing stability

Two different quantities are reported here, and they answer different questions.

**Re-run agreement** compares the same arm, loop, planner, precision and seed, run
again as a separate job on a different node. Six such pairs exist across the grid.

| | |
|---|---|
| Largest observed difference in `s / episode-replan` | **0.089%** (median 0.047%) over 6 pairs |
| How the pairs were chosen | matched first on recorded metadata — arm, loop, planner, precision, seed, post-objective-fix job set — then **filtered to those whose outputs came out bit-identical** |
| Why that matters | that second filter is a **selection**, so this figure is optimistic: any pair that diverged for any reason was dropped. It is the largest difference among six surviving CEM pairs, not a bound; further re-runs could exceed it |
| Coverage | all six are CEM cells. GD re-run agreement is **not measured at all**, and GD's cross-seed spread is wider, so it may well be worse |

**Cross-seed consistency** compares the three seeds. They are three different
workloads, so the spread below mixes workload variation with timing noise and does not
measure repeatability.

| Cell | off, per seed | on, per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 20.976/21.003/20.934 | 0.1% / 0.2% | −10.0% |
| closed loop, GD | 2.882/2.874/2.870 | 2.695/2.689/2.713 | 0.2% / 0.5% | −6.1% |
| open loop, CEM | 23.313/23.295/23.292 | 22.264/22.242/22.236 | 0.0% / 0.1% | −4.5% |
| open loop, GD | 2.835/2.853/2.849 | 4.659/4.670/4.495 | 0.3% / 2.1% | **+61.9%** |

The large effects are clear. The 61.9% regression and the 10.0% gain in closed loop
with CEM both sit far above any measured dispersion. The smaller gains of 4.5% and
6.1% are clear in direction but less tightly bounded. They are compared against
0.089%, a selected maximum over six CEM pairs, and GD re-run agreement is not
measured.

The synchronised-clock cross-check differed from these figures by up to 1.5
percentage points. Its direction was not shown to be systematic. Treat it as a
possible measurement error of that size on top of the dispersion above, which matters
most for the smallest gains.

## Timing metric

`s / episode-replan` is `t_act_s` summed over replans, divided by `n_active` summed
over the same replans. `t_act_s` times `agent.act` and nothing else. The timer stops
before `episode.step`, so **environment stepping is excluded**.

Dividing by `n_active` reports **amortised time per active episode-replan under each
arm's realised workload**. It normalises exposure, so an arm whose episodes retire
sooner is not credited for planning it never did. It does **not** make arms with
different retirement patterns strictly speed-comparable. Retirement changes the
distribution of batch sizes, and batch size affects GPU efficiency, the amortisation
of fixed overhead, and even kernel output. Exact speed attribution would need matching
`n_active` trajectories, or timings conditioned on batch size.

The timer still covers almost the whole run. Planning is 98–99.8% of wall time in
every closed-loop cell and 85–94% in open loop. The excluded remainder is recorded as
`env_and_other_s`.

`time.perf_counter()` does not synchronise the GPU, so CUDA work launched inside
`agent.act` can land outside the timed region. A synchronised wall clock agreed with
these figures to within 1.5 percentage points.
[measurement_protocol.md](measurement_protocol.md) covers the metric in more detail.

## Reference intervals

The ± figures come from an **unpaired** two-proportion formula, 1.96 SE at n=150. They
are 0.061 for closed loop with CEM, 0.100 for closed loop with GD, and 0.104 and 0.113
for open loop. The **formula** was fixed before the results. Its **values** depend on
the observed baseline rate, so they could not be known in advance.

The comparison is structurally **paired**, because a seed gives both arms the same
episodes. No per-episode outcomes are logged, though, so the within-pair covariance is
unknown and these values do not describe this design's sensitivity. They are an
arithmetic yardstick, not a test and not a claim of equivalence.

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

## Re-run commands

Run every cell at seeds 100, 101 and 102, at each of the two commits in Setup, then
pool the results. Add `planner.compile=true` for the compiled arm. One seed reproduces
one column only. This command runs closed loop with CEM at seed 100.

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

The three `~planner.*` deletions are required at those commits. There `plan_mpc`
carries a GD-shaped planner block, so `action_noise`, `sample_type` and `lr` survive
the `planner=cem` group swap and reach the CEM planner, which rejects them. Code
that includes the issue #78 fix does not have these keys, so leave the deletions out
there.

For open loop, use `--config-name=plan_cem` with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

For GD, use `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
+planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
`--config-name=plan_gd` for open loop.

To separate the first call from the settled cost, use the per-replan timings that the
run records in `per_iter_logs.json`. Differencing whole-process totals across runs
does not measure it.
