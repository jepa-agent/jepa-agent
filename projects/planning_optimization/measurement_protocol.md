# Measurement protocol

The planning-optimization write-ups share one measurement protocol, and this page
holds it. It gives the patch-encoder baseline and the scope of the timing metric. It
then describes the pooled-encoder grid with its noise floor and machine variation.

## Patch-encoder baseline

The baseline runs PushT with dataset goals, 50 episodes and seeds 100 / 101 / 102 on
one A100. Every change's patch-encoder table is measured against it.

| Cell | replans | seconds per replan | episode-replans | total planning |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 20 | 1164 s (50 live) → 93 s (4 live) | 386 | 149.9 min |
| closed loop, GD | 20 | 141 s (50 live) → 33 s (11 live) | 492 | 23.6 min |
| open loop, CEM | 1 | 1166 s, the one replan | 50 | 19.4 min |
| open loop, GD | 1 | 142 s, the one replan | 50 | 2.4 min |

Episode-replans are per seed, the mean of three, and total planning is the 3-seed mean.
It is a computed aggregate, not a separate stopwatch reading. It sums the `t_act_s`
behind the per-unit column, so `total = s / episode-replan × episode-replans` holds by
construction. Every total in these write-ups is that aggregate.

A replan is not a fixed cost. Active-set planning stops planning for an episode once it
finishes, so one call takes 1164 s with 50 live episodes and 93 s with 4. Open loop's
single replan costs the same as closed loop's first, because both plan 50 episodes.

Episode-replans are a sum, not a product. The count adds the live episodes at each
replan, so closed loop with CEM gives 386 and not 20 × 50 = 1000.

Closed loop costs 7.7x open loop with CEM and 9.8x with GD in total planning time,
although the per-unit cost is similar. The cheaper planner does more total work. GD
runs 492 episode-replans against CEM's 386, because it succeeds at 0.733 against 0.920
and fewer of its episodes retire.

## Scope of the timing metric

`s / episode-replan` is `t_act_s` summed over replans, divided by the live episodes
summed over the same replans.

### Per-unit cost

The per-unit cost holds as the batch shrinks. Per-replan time falls from 1164 s at 50
live episodes to 93 s at 4, while the cost per live episode stays at 23.25–23.28. That
is a 0.13% spread over a 12.5x change in batch size.

GD per-unit figures compare cleanly only at matched retirement. GD's cost per live
episode drifts about 7% as the active set shrinks, from 2.82 s at 50 episodes to 3.02
s at 11. When two arms retire episodes differently, a GD per-unit difference under
about 7% cannot be attributed to the change. When their active sets match replan by
replan, the drift is the same on both sides. This limits the per-unit column, not the
totals.

The patch grid has no unbiased repeatability control. Six same-arm re-run pairs exist
there and agree to 0.089%. They were filtered to pairs that agreed, though, so that
figure is a selected best case and not a floor. The pooled grid ran an unselected
control, described under [Noise floor](#noise-floor).

### Comparable workloads

A total is only comparable when the workload is. A change that moves success alters
how many episode-replans an arm plans, and an arm whose episodes retire sooner plans
less. Each write-up says whether its own totals are workload-matched.

Dividing by `n_active` does not make arms strictly speed-comparable. It reports the
amortised time per active episode-replan under each arm's realised workload. This
normalises exposure, so an arm whose episodes retire sooner gets no credit for the
planning it never did. Retirement still changes the distribution of batch sizes, and
batch size affects GPU efficiency and how well fixed overhead is amortised. Batch size
can even change kernel output, as the [encode-once write-up](encode_start_once.md)
documents. Exact speed attribution would need matching `n_active` trajectories, or
timings conditioned on batch size.

### Timer coverage

Total planning excludes the simulator. `t_act_s` times `agent.act` and nothing else,
and the timer stops before `episode.step`. **Environment stepping is excluded**, so a
run's wall clock is longer. The timer still covers almost the whole run. Planning is
98–99.8% of wall time in every closed-loop cell and 85–94% in open loop. The grid
records the excluded remainder as `env_and_other_s`.

The timer does not synchronise the GPU. `time.perf_counter()` lets CUDA work launched
inside `agent.act` finish outside the timed region. A synchronised wall clock agreed
with these figures to within 1.5 percentage points.

## Pooled encoder

The pooled encoder is a different model, not a setting. It keeps 1 token per frame,
where the patch encoder keeps 196. A pooled number is comparable to the pooled
baseline and the other pooled arms, and to nothing else. Never compare a pooled number
against a patch number in the same document.

## Terms and commits

"Baseline" means two different things across these documents. The table names each
use with the version it refers to.

| term | what it is | version |
| --- | --- | --- |
| `main` | the unchanged library, the reference for every **patch-encoder** comparison | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) |
| baseline (pooled) | the unchanged **pooled** configuration, run as an arm of this grid alongside the changed ones -- NOT `main` | [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) |
| arm | one configuration in the grid: the baseline, or the baseline plus exactly one change | same commit as the baseline |
| patch / pooled encoder | 196 tokens per frame against 1; different models, not settings | — |

The pooled baseline is not `main` because every pooled arm runs at one commit. A
comparison then isolates the change, not the difference between two branches. The
patch documents do compare against `main`, at the commit pinned above.

The pooled timings cannot be reproduced from this repository. Use them as reported
figures, not as a target to re-measure against.

## Pooled grid

| | |
| --- | --- |
| grid | 5 arms x {closed loop, open loop} x {CEM, GD} = 20 cells |
| seeds | 100 / 101 / 102, 50 episodes each |
| accelerator | A100 80GB, all cells |
| checkpoint | one, pinned by digest, verified per cell |
| closed loop | 20 replans x 5 env steps, staged objective |
| open loop | 1 replan x 25 env steps, terminal objective |
| commit | public [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) plus timing instrumentation, the same for every arm (see Terms above) |

The objective differs by loop, as in the original protocol.

## Pooled re-run

| | |
| --- | --- |
| checkpoint | the pooled world model trained for this work, `model_latest.pt`, md5 `b45cfc3c3e1ccd0d5071d64d8afba0cf` (548 MB) |
| commit | [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) for every arm (see Terms) |
| timing | `t_act_s` and `n_active` per replan in `per_iter_logs.json`, which this commit records. The grid's profiling harness is not part of this repository, so a rerun reproduces the metric, not the exact timings |
| arms | the pooled baseline, and the baseline plus each single change |
| accelerator | A100 80GB, enforced -- a timed run refuses to start on anything else |
| seeds | 100 / 101 / 102, 50 episodes each |

This command runs one closed-loop cell.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pooled model_latest.pt> env=pusht dataset=pusht task_source=dset \
  agent=planner planner=<cem|gd> n_evals=50 seed=<100|101|102> \
  max_replans=20 agent.n_taken_env_steps=5 objective=staged \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

At `c08b6110`, CEM needs three deletions. Add `'~planner.action_noise'
'~planner.sample_type' '~planner.lr'`. At that commit `plan_mpc` carries a GD-shaped
planner block, and those keys survive the `planner=cem` swap and reach
the CEM planner, which rejects them. Code that includes the issue #78 fix does
not have these keys, so leave the deletions out there.

For open loop, use `--config-name=plan_cem` (or `plan_gd`) with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

Each arm is the baseline plus one change, with that change's flag where it has one.
Reduced precision adds `planner.precision=bf16`, and the compiled predictor adds
`planner.compile=true`. The latent-entry rollout and fused attention have no flag,
because those changes are in the code and not in a setting. The command alone
therefore cannot reproduce the timings, since each arm also needs its change's
implementation.

Reporting must be off, with `n_plot_samples=0 decode_for_viz=false
save_latents=false`. If it is left on, a run measures video encoding, at 25.468 GB
against 0.468 GB on one cell.

## Noise floor

Two byte-identical baselines were launched independently in one submission, with 3
seeds each. Their differences estimate the combined run-to-run and placement
variation.

| cell | baseline A | baseline B | floor | worst paired seed |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3060 | 1.3072 | 0.09% | 0.26% |
| open loop, CEM | 1.3347 | 1.3307 | 0.30% | 0.61% |
| closed loop, GD | 0.1558 | 0.1569 | 0.70% | 3.00% |
| open loop, GD | 0.1272 | 0.1336 | 4.83% | 9.95% |

The values are seconds per episode planned, and each effect is classified by the rule below. It is a convention for a 3-seed design and **not a significance test**.

| verdict | rule |
| --- | --- |
| outside the floor | effect > 2x the cell's worst paired seed |
| marginal | effect > 1x |
| inside the floor | otherwise, reported as no result |

### Definitions

All quantities are seconds per episode planned. A bar denotes the mean over the three
seeds, and subscript *s* a single seed.

| term | formula |
| --- | --- |
| effect | \|b̄ / ā − 1\| — baseline mean over arm mean |
| floor | \|Ā / B̄ − 1\| — the two independently launched baselines, mean over mean |
| worst paired seed | max over *s* of \|A_s / B_s − 1\| |
| threshold | 2 × worst paired seed |

The rule did not fix the orientation of the ratio in advance, and |baseline/arm − 1|
and |arm/baseline − 1| differ. A borderline case takes the conservative verdict, not
the division that clears it. Its identity and figures are recorded only in the
relevant change write-up. A symmetric measure would give different thresholds. On
|log(arm / baseline)| every floor and threshold changes, and the borderline cell could
land on either side.

## Machine variation

The open loop with GD floor is 54x that of the tightest cell, 4.83% against 0.09%. Two hosts ran slow, while every host sampled more than once stayed within 3%.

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

## Timed grid and instrumented pass

Speed and memory come from one run, and the objective and per-round cost from another.

| | speed and memory | objective and per-round cost |
| --- | --- | --- |
| seeds | 3 | 1 |
| control | yes | none |
| status | the measurement | descriptive diagnostic |

The two are never run together, because timing each round adds work inside the
region that a speed comparison measures. The instrumented objective and per-round
measurements cannot be reproduced from the published repository. They are reported
as descriptive diagnostics for that reason as much as for the single seed. No timing
figure may come from the instrumented pass. It corroborates the speed numbers and
cannot revise them.

## Limits of the pooled numbers

The pooled numbers are not comparable with the patch numbers, because they come from a
different model. They are not an equivalence claim either. Success rates are reported
as observed, with no prespecified margin and no paired test.

The runs were not co-located. Both control arms ran in one submission, but the
scheduler chose their placement, and the floor includes whatever placement
contributed. The objective and per-round columns come from a single seed, and 50
episodes are not seed replication.
