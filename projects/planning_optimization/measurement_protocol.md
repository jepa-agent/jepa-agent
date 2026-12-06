# Measurement protocol

This page defines the setup, timing metric, noise estimates and re-run commands
that the planning-optimization write-ups share. Each write-up states only its
own commits and flag, and links here for the rest.

Two world models are measured. The **patch encoder** keeps 196 tokens per frame
and the **pooled encoder** keeps 1. They are different models, not settings, so
a pooled number compares only with the pooled baseline and the other pooled
arms, never with a patch number.

## Patch-encoder setup

Every patch-encoder table compares a change against `main` at
[`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a),
unless its write-up says otherwise. A bare `main` in the write-ups means that
commit.

| Setting | Value |
|---|---|
| Env / data | PushT, dataset goals |
| Episodes, seeds | 50 per seed; seeds 100, 101, 102 (150 pooled per cell) |
| Goal horizon | 25 |
| closed loop | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| open loop | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| TF32 matmul | Off, so an fp32 baseline is true full precision |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Patch-encoder baseline

The unchanged baseline costs the following in each cell.

| Cell | replans | seconds per replan | episode-replans | total planning |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 20 | 1164 s (50 live) → 93 s (4 live) | 386 | 149.9 min |
| closed loop, GD | 20 | 141 s (50 live) → 33 s (11 live) | 492 | 23.6 min |
| open loop, CEM | 1 | 1166 s, the one replan | 50 | 19.4 min |
| open loop, GD | 1 | 142 s, the one replan | 50 | 2.4 min |

Episode-replans are the per-seed mean of three seeds. Total planning is the
3-seed mean of `t_act_s` summed over replans, so `total = s / episode-replan ×
episode-replans` holds by construction. Every total in the write-ups is this
computed aggregate, not a separate stopwatch reading.

A replan is not a fixed cost. Active-set planning stops planning for an episode
once it finishes, so one closed-loop CEM replan takes 1164 s with 50 live
episodes and 93 s with 4. Open loop's single replan costs the same as closed
loop's first, because both plan 50 episodes. Episode-replans add up the live
episodes at each replan, so closed loop with CEM gives 386, not 20 × 50 = 1000.

In total planning time, closed loop costs 7.7x open loop with CEM and 9.8x with
GD, although the per-unit cost is similar. GD runs 492 episode-replans against
CEM's 386, because it succeeds at 0.733 against 0.920 and fewer of its
episodes retire.

## Timing metric

`s / episode-replan` is `t_act_s` summed over replans, divided by `n_active`
summed over the same replans.

```python
# run_episode in jepa_agent/agents/episode.py; each logged entry becomes one line of per_iter_logs.json
t0 = time.perf_counter()
actions = agent.act(view)  # view: the live episodes
t_act = time.perf_counter() - t0
feedback = episode.step(actions, episode_idx=view.episode_idx)
n_active = len(view.episode_idx)
episode.log({"t_act_s": t_act, "n_active": n_active, **(agent.adapt(feedback) or {})})

# s / episode-replan for one run
rows = [json.loads(line) for line in open("per_iter_logs.json")]
s_per_episode_replan = sum(r["t_act_s"] for r in rows) / sum(r["n_active"] for r in rows)
```

### Per-unit cost

With CEM, the per-unit cost holds as the batch shrinks. Per-replan time falls
from 1164 s at 50 live episodes to 93 s at 4, while the cost per live episode
stays at 23.25–23.28 s. That is a 0.13% spread over a 12.5x change in batch
size.

With GD, the cost per live episode drifts about 7% as the active set shrinks,
from 2.82 s at 50 episodes to 3.02 s at 11. When two arms retire episodes
differently, a GD per-unit difference under about 7% cannot be attributed to
the change. When their active sets match replan by replan, the drift is the
same on both sides. The drift limits the per-unit column, not the totals.

### Comparable workloads

A total is comparable only when the workload is. A change that moves success
changes how many episode-replans an arm plans, so each write-up says whether
its totals are workload-matched.

Dividing by `n_active` normalises exposure, so an arm whose episodes retire
sooner gets no credit for planning it never did. It still does not make arms
strictly speed-comparable. Retirement changes the distribution of batch sizes,
and batch size affects GPU efficiency, how well fixed overhead is amortised and
even kernel output, as [Encode the start once](encode_start_once.md#parity)
shows. Exact attribution would need matching `n_active` trajectories, or
timings conditioned on batch size.

### Timer coverage

The timer covers `agent.act` only and stops before `episode.step`, so
**environment stepping is excluded** and a run's wall clock is longer. Planning
is still 98–99.8% of wall time in every closed-loop cell and 85–94% in open
loop.

The timer does not synchronise the GPU, so CUDA work launched inside
`agent.act` can finish outside the timed region. A synchronised wall clock
agreed with these figures to within 1.5 percentage points, and its direction
was not shown to be systematic. Treat it as a possible measurement error of
that size, which matters most for the smallest gains.

### Repeatability

The patch grid has no unbiased repeatability control. Six re-run pairs exist,
each the same arm, loop, planner, precision and seed run again as a separate
job on a different node. The pooled grid ran an unselected control, described
under [Noise floor](#noise-floor).

| | |
|---|---|
| Largest observed difference in `s / episode-replan` | **0.089%** (median 0.047%) over 6 pairs |
| How the pairs were chosen | matched on arm, loop, planner, precision and seed, then **filtered to those whose outputs came out bit-identical** |
| Why that matters | that second filter is a **selection**, so this figure is optimistic: any pair that diverged for any reason was dropped. It is the largest difference among six surviving CEM pairs, not a bound; further re-runs could exceed it |
| Coverage | all six are CEM cells. GD re-run agreement is **not measured at all**, and GD's cross-seed spread is wider, so it may well be worse |

Each write-up also gives a cross-seed table. The three seeds are different
workloads, so their spread mixes workload variation with timing noise and does
not measure repeatability.

## Success differences

Success rates are reported as measured. At 150 episodes per cell, a difference
of a few episodes cannot be separated from run-to-run variation, and the
per-episode outcomes a paired comparison needs are not logged. The success
panel in each figure is descriptive for the same reason.

The reference values come from an **unpaired** two-proportion formula, 1.96 SE
at n = 150, using the baseline rate. The formula was fixed before the results.
The values are 0.061 for closed loop with CEM, 0.100 for closed loop with GD,
0.104 for open loop with CEM and 0.113 for open loop with GD.

```python
# reference value for one cell; p is the baseline success rate, n = 150 episodes
ref = 1.96 * math.sqrt(2 * p * (1 - p) / n)  # p = 0.920 gives 0.061
```

The comparison is structurally paired, because a seed gives both arms the same
episodes. The within-pair covariance is unknown, so these values do not
describe the design's sensitivity. They are an arithmetic yardstick, not a test
and not a claim of equivalence.

## Re-run commands

Run every cell at seeds 100, 101 and 102 at both commits a write-up compares,
add that write-up's flag where it has one, then pool the seeds. This command
runs `main` in closed loop with CEM at seed 100.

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

At every commit these write-ups compare, CEM needs the three `~planner.*`
deletions. There `plan_mpc` carries a GD-shaped planner block, and its
`action_noise`, `sample_type` and `lr` keys survive the `planner=cem` swap and
reach the CEM planner, which rejects them. Code that includes commit 96a140d
does not have these keys, so leave the deletions out there.

For open loop, use `--config-name=plan_cem` with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

For GD, replace the CEM planner overrides and the deletions with `planner=gd
planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`. Use `--config-name=plan_gd` for open loop.

Keep reporting off with `n_plot_samples=0 decode_for_viz=false
save_latents=false`. With it on, a run measures video encoding, at 25.468 GB
against 0.468 GB on one cell.

## Pooled encoder

The pooled grid measures each change on the pooled encoder. Its numbers compare
only with each other, and they cannot be reproduced from this repository. Use
them as reported figures, not as a target to re-measure.

### Terms and commits

"Baseline" means two different things across the write-ups.

| term | what it is | version |
| --- | --- | --- |
| `main` | the unchanged library, the reference for every **patch-encoder** comparison | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) |
| baseline (pooled) | the unchanged **pooled** configuration, run as an arm of this grid alongside the changed ones, not `main` | [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) |
| arm | one configuration in the grid: the baseline, or the baseline plus exactly one change | same commit as the baseline |

Every pooled arm runs at one commit, so a comparison isolates the change rather
than the difference between two branches.

### Pooled grid

| | |
| --- | --- |
| grid | 5 arms x {closed loop, open loop} x {CEM, GD} = 20 cells |
| seeds | 100 / 101 / 102, 50 episodes each |
| accelerator | A100 80GB, all cells, enforced: a timed run refuses to start on anything else |
| checkpoint | the pooled world model trained for this work, `model_latest.pt`, md5 `b45cfc3c3e1ccd0d5071d64d8afba0cf` (548 MB), verified per cell |
| closed loop | 20 replans x 5 env steps, staged objective |
| open loop | 1 replan x 25 env steps, terminal objective |
| commit | public [`c08b6110`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/c08b6110) plus timing instrumentation, the same for every arm |
| timing | `t_act_s` and `n_active` per replan, from `per_iter_logs.json`. The grid's profiling harness is not in this repository, so a re-run reproduces the metric, not the exact timings |

Pooled timings include the first, cold call. This command runs one closed-loop
cell.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pooled model_latest.pt> env=pusht dataset=pusht task_source=dset \
  agent=planner planner=<cem|gd> n_evals=50 seed=<100|101|102> \
  max_replans=20 agent.n_taken_env_steps=5 objective=staged \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

With CEM, add the three deletions from [Re-run commands](#re-run-commands). For
open loop, use `--config-name=plan_cem` or `plan_gd` with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

Each arm is the baseline plus one change, with that change's flag where it has
one. Reduced precision adds `planner.precision=bf16`, and the compiled
predictor adds `planner.compile=true`. Encode-once and fused attention have no
flag, so each of those arms also needs the change's code.

### Noise floor

Two byte-identical baselines were launched independently in one submission,
with 3 seeds each. Their differences estimate the combined run-to-run and
placement variation.

| cell | baseline A | baseline B | floor | worst paired seed |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3060 | 1.3072 | 0.09% | 0.26% |
| open loop, CEM | 1.3347 | 1.3307 | 0.30% | 0.61% |
| closed loop, GD | 0.1558 | 0.1569 | 0.70% | 3.00% |
| open loop, GD | 0.1272 | 0.1336 | 4.83% | 9.95% |

Values are seconds per episode planned. Each effect is classified by the rule
below, a convention for a 3-seed design and **not a significance test**.

| verdict | rule |
| --- | --- |
| outside the floor | effect > 2x the cell's worst paired seed |
| marginal | effect > 1x |
| inside the floor | otherwise, reported as no result |

A bar denotes the mean over the three seeds, and subscript *s* a single seed.

| term | formula |
| --- | --- |
| effect | \|b̄ / ā − 1\|, baseline mean over arm mean |
| floor | \|Ā / B̄ − 1\|, the two independently launched baselines, mean over mean |
| worst paired seed | max over *s* of \|A_s / B_s − 1\| |
| threshold | 2 × worst paired seed |

The rule did not fix the orientation of the ratio in advance, and the two
orientations, |baseline/arm − 1| and |arm/baseline − 1|, differ. A borderline
case takes the conservative verdict, and its write-up records it. A symmetric
measure such as |log(arm / baseline)| would change every floor and threshold,
and the borderline cell could land on either side.

### Machine variation

The open-loop GD floor is 54x that of the tightest cell, 4.83% against 0.09%.
Two hosts ran slow, while every host sampled more than once stayed within 3%.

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
| cause | **unknown**: one observation per slow host, so neither the hardware variant nor the CPU commitment is shown to cause the slowdown |
| exclusions | none. Dropping slow runs selects on the outcome, and the floor was measured under the same exposure |
| what matters | **asymmetry**, an arm meeting more slow hosts than its baseline. Flagged per arm where it occurred |

### Timed grid and instrumented pass

Speed and memory come from the timed grid. The objective and per-round cost
come from a separate, untimed instrumented pass, because timing each round adds
work inside the region a speed comparison measures.

| | speed and memory | objective and per-round cost |
| --- | --- | --- |
| seeds | 3 | 1 |
| control | yes | none |
| status | the measurement | descriptive diagnostic |

The instrumented pass cannot be reproduced from the published repository. It
corroborates the timed grid and cannot revise it, so no timing figure and no
comparison between changes comes from it.

### Limits of the pooled numbers

The pooled numbers are not an equivalence claim. Success rates are reported as
observed, with no prespecified margin and no paired test. The runs were not
co-located. Both control arms ran in one submission, but the scheduler chose
their placement, and the floor includes whatever placement contributed. The
objective and per-round columns come from a single seed, and 50 episodes are
not seed replication.
