# Fused attention

**Change**: the world-model predictor's attention runs as one fused PyTorch kernel
instead of four hand-written steps (score, mask, normalise, weight). Same maths,
different execution.

**Result**: about a third less time and roughly half to two-thirds less memory, in
every cell, with pooled success unchanged. The largest win of the four changes
measured.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). **All cells below run
at full precision (fp32)**, which is what this change is measured at throughout.
`closed loop` allows up to 20 replans with 5 env steps per executed replan; `open loop`
is 1 replan, 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 15.90 (**−31.7%**) | 13.2 → 4.0 GB (**−69.3%**) |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → 0.80/0.68/0.72 | 2.88 → 1.91 (**−33.6%**) | 44.1 → 20.9 GB (**−52.6%**) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 15.94 (**−31.6%**) | 13.2 → 4.0 GB (**−69.4%**) |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 1.88 (**−33.9%**) | 44.1 → 20.9 GB (**−52.6%**) |

- **memory is the bigger prize**: GD's peak drops 44.1 → 20.9 GB, freeing ~23 GB;
  CEM's 13.2 → 4.0 GB. Both arms already fit the 80 GB card, so nothing was
  failing — what changes is headroom for more candidates, or a smaller card
- **closed loop + GD is the only cell whose per-seed success differs** (0.78/0.70/0.72 →
  0.80/0.68/0.72), moving in both directions and pooling to the same rate. The
  other three match seed for seed
- **the saving holds without re-planning**, so it is not an artefact of the loop

![fused attention, patch encoder](assets/patch_sdpa.png)

*The table above, plotted: seconds per episode-replan on a log scale, peak memory, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
fused attention. The success panel is descriptive; three seeds do not
support reading a few points as a result.*

## The same change on the pooled encoder

Second model, 1 token per frame against 196. Protocol, floor, caveats and the
definition of "baseline" in this section -- which is the unchanged pooled arm,
not `main` -- and how to re-run: `measurement_protocol.md`. This row compares the
baseline against fused attention at commit `6edafa73`, the same commit for both, with
no flag: the change is in the code on the arm branch. 3 seeds, A100, cold-inclusive.

![fused attention against baseline](assets/pooled_sdpa.png)

*The table above, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against fused attention, for all four cells. Dots on the
success panel are the three individual seeds: that panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | s/episode off → on | speed | worst pair | threshold (2x) | verdict |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3384 | 0.98x | 0.26% | 0.52% | outside the floor |
| open loop, CEM | 1.3387 → 1.3485 | 0.99x | 0.61% | 1.22% | marginal |
| closed loop, GD | 0.1664 → **0.1269** | **1.31x** | 3.00% | 6.00% | outside the floor |
| open loop, GD | 0.1282 → **0.1058** | **1.21x** | 9.95% | 19.9% | marginal |

Peak memory 1.070 GB unchanged in the CEM cells, 0.509 GB in the GD cells.
Success unchanged except closed loop + GD, 0.567 → 0.553.

- **CEM**: a small slowdown, not a null. closed loop + CEM is 2.4% slower, outside its 0.52%
  threshold; open loop + CEM at 0.73% is marginal
- **GD**: closed loop is faster by a margin outside its floor; open loop at 1.21x is
  marginal, its effect straddling the threshold depending on ratio orientation. Still the
  clearest split by planner in the pooled grid, and one the patch measurements did not show
- **token count as context, not cause**: this predictor attends over 3 tokens against 588 on the patch encoder, which is consistent with the CEM result and does not account for the GD one. Both planners see the same 3 tokens. Neither result is explained here
- **a tight floor licenses a small claim**: closed loop + CEM clears its 0.52% threshold (2x the 0.26% worst pair) on a 2.4% effect; open loop + CEM at 0.73% clears its 0.61% worst pair but not the 1.22% threshold, so it is marginal

### Corroboration from the instrumented pass

A separate untimed run on an instrumented branch measured the per-round cost. It is
single-seed and uncontrolled, so it corroborates the table above and cannot revise it.
These values are descriptive: do not use them to compare changes or to revise the
controlled timing result.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.98x | 0.98x |
| closed loop, GD | 1.31x | 1.17x |
| open loop, CEM | 0.99x | 1.00x |
| open loop, GD | 1.21x | 1.40x |

## Which kernel runs

- **measured, not inferred**: torch 2.13 exposes no way to ask which backend it
  would pick, so an earlier guessed answer was discarded. A predictor-sized
  attention call is profiled and identified from the GPU op that executes; the
  check refuses to report on zero or multiple matches
- **result**: the memory-efficient implementation, at both precisions

## Agreement at the kernel, measured separately

Distinct from the planning figures below, and easy to confuse with them.

- **full precision**: measured maximum absolute difference of **1.2e-07** between
  the fused and manual outputs in eval mode — a maximum over the tensors
  `test_fused_attention_matches_the_manual_computation` exercises, not a
  guaranteed bound
- **the figure is fp32 only**: run in bf16 the same comparison is about
  **3.4e-03**, roughly 28,000x larger, so it must not be read as covering
  reduced precision
- both are recorded in `CHANGELOG.md` and that test's docstring

### And does that kernel error reach planning?

A numerical difference at the kernel says nothing about whether plans get worse,
so it was measured. Both arms ran on one branch carrying this change AND reduced
precision, so precision is the only thing that differs between them; comparing
against a branch without reduced precision would confound precision with the
code difference between two branches. Closed loop, 50 episodes, paired within
seed. A test asserts bf16 reaches the fused kernel rather than the math
fallback, so these rows are about the fused path.

| planner | full precision | reduced precision | paired change |
| --- | --- | --- | --- |
| sampling | 0.94 / 0.94 / 0.88 | 0.94 / 0.98 / 0.88 | **+0.013** |
| gradient | 0.78 / 0.72 / 0.70 | 0.66 / 0.68 / 0.66 | **-0.067** |

Success rate at seeds 100 / 101 / 102.

- **the sampling planner shows no degradation**: identical at two seeds, four
  points higher at the third
- **the gradient planner is lower in all three seed pairs**, by 12, 4 and 4
  points, a paired mean of **-6.7**
- **consistent but unresolved**: the estimand is that paired mean, not the
  individual deltas. Three pairs all falling the same way is suggestive and no
  more -- a two-sided sign test on three pairs gives 0.25 whatever the sizes --
  and no episode-level paired analysis was run, which would need matching
  episode identities first
- **it is not independent of the reduced-precision write-up**, which reports the
  same direction for the gradient planner on its own. This shows the kernel
  change does not rescue that, not that the kernel change causes it
- **speed, for context**: sampling 99 -> 25 min and gradient 16 -> 5 min per run,
  so the reduced-precision speedup survives the kernel change

## Does it change planner outputs?

Relative difference in mean final `state_dist` versus `main`:

| Planner | How it uses the model | open loop | closed loop |
|---|---|---|---|
| CEM | forward only | 1.5e-08 | 1.7e-09 |
| GD | differentiates through it | **5.3e-03** | **2.9e-02** |

- **CEM**: the mean agrees to six decimal places (37.905530 open loop, 87.306023
  closed loop). Close, not identical — the relative difference is small but nonzero.
  **These figures are seed 100 alone**; the metrics table further down reports
  three-seed means, which is why its numbers differ
- **GD**: differs in the first decimal, and the gap grows ~5x under closed loop, which
  allows up to twenty replans rather than one
- **likely reason, untested**: CEM only runs the model forward and a difference
  this small did not reorder its candidate ranking in these runs; GD
  differentiates through the model 100 times per plan, so it enters every step.
  Whether the cause is the fused kernel's derivative or forward differences
  propagating into the gradients is **not tested**. Separating them requires a
  controlled forward/backward comparison at fixed inputs; a shortened planner run
  would not do it, because a different forward changes the backward's inputs
- **pooled GD success did not worsen** (0.733 → 0.733 closed loop, 0.533 → 0.533
  open loop), but per seed it moves both ways under closed loop. This is about agreement,
  not about planning quality

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 30.71 | 0.084 → 0.084 | 13.79 → 4.46 GB |
| closed loop, GD | 50.86 → 52.68 | 0.707 → 0.467 | 1.218 → 1.239 | 46.57 → 21.33 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 79.7 | 0.170 → 0.170 | 13.79 → 4.46 GB |
| open loop, GD | 47.10 → 47.24 | 1.423 → 0.940 | 13.053 → 12.883 | 46.57 → 21.32 GB |

- **CEM matches to the precision shown** on every quality metric — the table is
  rounded, so this is agreement at that resolution, not exactness; GD moves slightly in both
  directions (`state_dist` worse, final loss better at open loop), consistent
  with the numerical divergence above rather than a quality trend
- **reserved memory falls as far as allocated does**, so the saving is real and
  not an allocator artefact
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

| Cell | `main` per seed | this branch per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 15.901/15.896/15.895 | 0.1% / 0.0% | −31.7% |
| closed loop, GD | 2.882/2.874/2.870 | 1.907/1.917/1.901 | 0.2% / 0.4% | −33.6% |
| open loop, CEM | 23.313/23.295/23.292 | 15.909/15.909/15.988 | 0.0% / 0.3% | −31.6% |
| open loop, GD | 2.835/2.853/2.849 | 1.867/1.886/1.887 | 0.3% / 0.6% | −33.9% |

- **the effect dwarfs both quantities**: ~32% against the 0.089% largest observed
  re-run difference and at most 0.6% cross-seed spread. Even allowing that both
  figures are optimistic, nothing here is close to them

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
- an arithmetic yardstick, not a test and not a claim of equivalence. All four
  deltas are 0.000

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
| Commits compared | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) (`main`; every bare `main` in this document is that commit) against [`47f747d`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/47f747d11a3d07c071a3be43f849cc186c8ba10d) — *Use the fused attention kernel in the predictor*. The branch has moved since: `main` was merged in afterwards, so these rows describe the branch at `47f747d` and not its head |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run

Run every cell at seeds 100, 101 and 102, from this checkout and from `main`, then
pool. One seed reproduces one column only.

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
- **timing metric**: `s / episode-replan` is `t_act_s` summed over replans divided
  by `n_active` summed over the same replans, both in `per_iter_logs.json`
