# Measurement protocol: what each encoder's baseline costs, and what the timing supports

This document holds what the four write-ups share: the patch-encoder baseline, then
the pooled grid's protocol, noise floor and machine variation.

## The patch-encoder baseline

PushT, dataset goals, 50 episodes, seeds 100 / 101 / 102, one A100. Every change's
patch-encoder table is measured against this.

| Cell | replans | seconds per replan | episode-replans | total planning |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 20 | 1164 s (50 live) → 93 s (4 live) | 386 | 149.9 min |
| closed loop, GD | 20 | 141 s (50 live) → 33 s (11 live) | 492 | 23.6 min |
| open loop, CEM | 1 | 1166 s, the one replan | 50 | 19.4 min |
| open loop, GD | 1 | 142 s, the one replan | 50 | 2.4 min |

Episode-replans are per seed, the mean of three; total planning is the 3-seed mean.
Total planning is a computed aggregate, not a separate stopwatch reading: it is the
summed `t_act_s` behind the per-unit column, so `total = s / episode-replan ×
episode-replans` holds by construction. Every total in these write-ups is that
aggregate.

- **a replan is not a fixed cost**: active-set planning stops planning for an episode
  once it finishes, so one call takes 1164 s with 50 live episodes and 93 s with 4.
  Open loop's single replan costs the same as closed loop's first, since both plan 50
- **episode-replans is a sum, not a product**: it adds the live episodes at each
  replan, so closed loop + CEM is 386 and not 20 × 50 = 1000
- **closed loop costs 7.7x (CEM) and 9.8x (GD) open loop** in total planning time,
  despite a similar per-unit cost
- **the cheaper planner does more total work**: GD runs 492 episode-replans against
  CEM's 386, because at 0.733 success against 0.920 fewer of its episodes retire

### What `s / episode-replan` supports

`t_act_s` summed over replans, divided by the live episodes summed over the same
replans.

- **the per-unit cost holds as the batch shrinks**: per-replan time falls from 1164 s at
  50 live episodes to 93 s at 4 while the cost per live episode holds at 23.25–23.28 —
  a 0.13% spread over a 12.5x change in batch size
- **GD per-unit figures compare cleanly only at matched retirement**: GD's cost per
  live episode drifts about 7% as the active set shrinks, 2.82 s at 50 episodes against
  3.02 s at 11. When two arms retire episodes differently, a GD per-unit difference
  under about 7% cannot be attributed to the change; when their active sets match
  replan by replan, the drift is the same on both sides. It is a limit of the per-unit
  column, not of the totals
- **the patch grid has no unbiased repeatability control**: six same-arm re-run pairs
  exist there and agree to 0.089%, but they were filtered to pairs that agreed, so that
  figure is a selected best case and not a floor. The pooled grid ran an unselected
  control — see the noise floor below
- **total planning excludes the simulator**: `t_act_s` times `agent.act` and nothing
  else — the timer stops before `episode.step`, so **environment stepping is
  excluded** and a run's wall clock is longer
- **a total is only comparable when the workload is**: a change that moves success
  alters how many episode-replans an arm plans, and an arm retiring sooner plans less.
  Each write-up says whether its own totals are workload-matched
- **dividing by `n_active` does not make arms strictly speed-comparable**: it reports
  amortised time per active episode-replan under each arm's realised workload, which
  normalises exposure — an arm whose episodes retire sooner is not credited for the
  planning it never did. But retirement changes the distribution of batch sizes, and
  batch size affects GPU efficiency and fixed-overhead amortisation; batch size can
  even change kernel output, as the encode-once write-up documents. Exact speed
  attribution would need matching `n_active` trajectories, or timings conditioned on
  batch size
- **it covers almost the whole run anyway**: planning is 98–99.8% of wall time in every
  closed loop cell and 85–94% in open loop. The excluded remainder is recorded as
  `env_and_other_s`
- **the timer does not synchronise the GPU**: `time.perf_counter()` lets CUDA work
  launched inside `agent.act` land outside the timed region. A synchronised wall clock
  agreed with these figures to within 1.5 percentage points

## Pooled encoder

- **different model, not a setting**: 1 token per frame; the patch encoder keeps 196
- **comparable to**: the pooled baseline and the other pooled arms, nothing else
- **never compare**: a pooled number against a patch number in the same document

## Terms, and which version each names

"Baseline" means two different things across these documents, so each use is
named here with the version it refers to.

| term | what it is | version |
| --- | --- | --- |
| `main` | the unchanged library, the reference for every **patch-encoder** comparison | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) |
| baseline (pooled) | the unchanged **pooled** configuration, run as an arm of this grid alongside the changed ones -- NOT `main` | [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) |
| arm | one configuration in the grid: the baseline, or the baseline plus exactly one change | same commit as the baseline |
| patch / pooled encoder | 196 tokens per frame against 1; different models, not settings | — |

- **why the pooled baseline is not `main`**: every pooled arm runs at one commit, so a
  comparison isolates the change rather than the difference between two branches. The
  patch documents do compare against `main`, at the commit pinned above
- **the pooled timings are not reproducible from this repository**: use them as
  reported figures, not as a target to re-measure against

## What was run

| | |
| --- | --- |
| grid | 5 arms x {closed loop, open loop} x {CEM, GD} = 20 cells |
| seeds | 100 / 101 / 102, 50 episodes each |
| accelerator | A100 80GB, all cells |
| checkpoint | one, pinned by digest, verified per cell |
| closed loop | 20 replans x 5 env steps, staged objective |
| open loop | 1 replan x 25 env steps, terminal objective |
| commit | public [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) plus timing instrumentation, the same for every arm (see Terms above) |

- **the objective differs by loop**: as in the original protocol

## Re-running these numbers

| | |
| --- | --- |
| checkpoint | the pooled world model trained for this work, `model_latest.pt`, md5 `b45cfc3c3e1ccd0d5071d64d8afba0cf` (548 MB) |
| commit | [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) for every arm (see Terms) |
| timing | `t_act_s` and `n_active` per replan in `per_iter_logs.json`, which this commit records. The grid's profiling harness is not part of this repository, so a rerun reproduces the metric, not the exact timings |
| arms | the pooled baseline, and the baseline plus each single change |
| accelerator | A100 80GB, enforced -- a timed run refuses to start on anything else |
| seeds | 100 / 101 / 102, 50 episodes each |

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pooled model_latest.pt> env=pusht dataset=pusht task_source=dset \
  agent=planner planner=<cem|gd> n_evals=50 seed=<100|101|102> \
  max_replans=20 agent.n_taken_env_steps=5 objective=staged \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

- **CEM at this commit needs three deletions**: add `'~planner.action_noise'
  '~planner.sample_type' '~planner.lr'`. At this commit `plan_mpc` carries a GD-shaped planner
  block, and those keys survive the `planner=cem` swap and reach `CEMPlanner.__init__`, which
  rejects them. Code that includes the issue #78 fix no longer has them; leave the deletions out
  there
- **open loop instead**: `--config-name=plan_cem` (or `plan_gd`) with `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **each arm is the baseline plus one change, and a flag where it has one**: reduced precision adds
  `planner.precision=bf16` and the compiled predictor `planner.compile=true`; the
  latent-entry rollout and fused attention carry no flag, because the change is in the
  code rather than in a setting
- **reporting must be off**: `n_plot_samples=0 decode_for_viz=false save_latents=false`.
  Left on, a run measures video encoding -- 25.468 GB against 0.468 GB on one cell
- **the command alone cannot reproduce the timings**: each arm also needs its
  change's implementation

## Noise floor

Two byte-identical baselines, launched independently in one submission, 3 seeds each.
Their differences estimate combined run-to-run and placement variation.

| cell | baseline A | baseline B | floor | worst paired seed |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3060 | 1.3072 | 0.09% | 0.26% |
| open loop, CEM | 1.3347 | 1.3307 | 0.30% | 0.61% |
| closed loop, GD | 0.1558 | 0.1569 | 0.70% | 3.00% |
| open loop, GD | 0.1272 | 0.1336 | 4.83% | 9.95% |

Seconds per episode planned. Classification, a convention for a 3-seed design and **not
a significance test**:

| verdict | rule |
| --- | --- |
| outside the floor | effect > 2x the cell's worst paired seed |
| marginal | effect > 1x |
| inside the floor | otherwise, reported as no result |

**Definitions, as computed.** All quantities are seconds per episode planned; a bar
denotes the mean over the three seeds, and subscript *s* a single seed.

| term | formula |
| --- | --- |
| effect | \|b̄ / ā − 1\| — baseline mean over arm mean |
| floor | \|Ā / B̄ − 1\| — the two independently launched baselines, mean over mean |
| worst paired seed | max over *s* of \|A_s / B_s − 1\| |
| threshold | 2 × worst paired seed |
- **the rule did not pre-specify ratio orientation**: |baseline/arm − 1| and |arm/baseline − 1| differ. A borderline case takes the conservative verdict rather than the division that clears it; its identity and figures are recorded only in the relevant change write-up
- **a symmetric measure would give different thresholds**: on |log(arm / baseline)| every floor and threshold changes, and the borderline cell could land either side

## Machine variation, and what was verified

The open loop + GD floor is 54x the tightest cell's, 4.83% against 0.09%. Two hosts ran slow;
every host sampled more than once stayed within 3%.

| host | CPUs | host RAM | CPU committed elsewhere | deviation |
| --- | --- | --- | --- | --- |
| ga003 | **64** | **512 GB** | 88% | **+11.2%** |
| ga028 | 80 | 1028 GB | **91%** | **+12.5%** |
| ga020 | 80 | 1028 GB | 31% | +1.1% |
| ga043 / ga025 / ga042 | 80 | 1028 GB | — | +0.9% / −0.1% / −2.9% |

| | |
| --- | --- |
| pool composition | **9 of 43** A100 hosts are the 64-CPU / 512 GB variant |
| all in | the same entitlement lanes, so the scheduler draws from one mixed pool |
| cause | **unknown** — one observation per slow host, so neither the hardware variant nor the CPU commitment is shown to cause the slowdown |
| exclusions | none. Dropping slow runs selects on the outcome, and the floor was measured under the same exposure |
| what matters | **asymmetry** — an arm meeting more slow hosts than its baseline. Flagged per arm where it occurred |

## Two runs, and why a number may not cross

| | speed and memory | objective and per-round cost |
| --- | --- | --- |
| seeds | 3 | 1 |
| control | yes | none |
| status | the measurement | descriptive diagnostic |

- **why split**: timing each round adds work inside the region a speed comparison measures, so the two are never run together
- **the instrumented objective and per-round measurements are not reproducible from
  the published repository**: they are reported as descriptive diagnostics for that
  reason as much as for the single seed
- **hard rule**: no timing figure may be sourced from the instrumented pass. It corroborates the speed numbers and cannot revise them

## What these numbers are not

- **not patch-comparable**: different model
- **not an equivalence claim**: success rates as observed, no prespecified margin, no paired test
- **not co-located**: both control arms ran in one submission, but placement is the scheduler's; the floor includes whatever placement contributed
- **single seed** for the objective and per-round columns: 50 episodes is not seed replication
