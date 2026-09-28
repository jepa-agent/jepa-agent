# Pooled encoder: measurement protocol, noise floor and machine variation

Each change's own write-up carries a `The same change on the pooled encoder` section.
Everything common to all four is here, so a correction lands once.

- **different model, not a setting**: 1 token per frame; the patch encoder keeps 196
- **comparable to**: the pooled baseline and the other pooled arms, nothing else
- **never compare**: a pooled number against a patch number in the same document

## Terms, and which version each names

"Baseline" means two different things across these documents, so each use is
named here with the version it refers to.

| term | what it is | version |
| --- | --- | --- |
| `main` | the unchanged library, the reference for every **patch-encoder** comparison | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) |
| baseline (pooled) | the unchanged **pooled** configuration, run as an arm of this grid alongside the changed ones -- NOT `main` | `6edafa73`, local only, cannot be linked |
| arm | one configuration in the grid: the baseline, or the baseline plus exactly one change | same commit as the baseline |
| patch / pooled encoder | 196 tokens per frame against 1; different models, not settings | — |

- **why the pooled baseline is not `main`**: every pooled arm runs at one commit, so a
  comparison isolates the change rather than the difference between two branches. The
  patch documents do compare against `main`, at the commit pinned above
- **why one of them cannot be linked**: the pooled grid ran from a local branch that was
  never pushed, so there is no URL to point at. Stating that is more use than a link
  that would 404

## What was run

| | |
| --- | --- |
| grid | 5 arms x {closed loop, open loop} x {CEM, GD} = 20 cells |
| seeds | 100 / 101 / 102, 50 episodes each |
| accelerator | A100 80GB, all cells |
| checkpoint | one, pinned by digest, verified per cell |
| closed loop | 20 replans x 5 env steps, staged objective |
| open loop | 1 replan x 25 env steps, terminal objective |
| commit | `6edafa73`, the same for every arm (see Terms above) |

- **objective differs by loop on purpose**: matches the original protocol. An earlier attempt ran open loop against the staged objective and was discarded

## Re-running these numbers

| | |
| --- | --- |
| checkpoint | the pooled world model trained for this work, `model_latest.pt`, md5 `b45cfc3c3e1ccd0d5071d64d8afba0cf` (548 MB) |
| commit | `6edafa73` for every arm (see Terms) |
| arm branches | baseline on the pooled ladder; one branch per change, each the baseline plus that one change |
| accelerator | A100 80GB, enforced -- a timed run refuses to start on anything else |
| seeds | 100 / 101 / 102, 50 episodes each |

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pooled model_latest.pt> env=pusht dataset=pusht task_source=dset \
  agent=planner planner=<cem|gd> n_evals=50 seed=<100|101|102> \
  max_replans=20 agent.n_taken_env_steps=5 objective=staged \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

- **open loop instead**: `--config-name=plan_cem` (or `plan_gd`) with `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **the arm is the branch, plus a flag where the change has one**: reduced precision adds
  `planner.precision=bf16` and the compiled predictor `planner.compile=true`; the
  latent-entry rollout and fused attention carry no flag, because the change is in the
  code rather than in a setting
- **reporting must be off**: `n_plot_samples=0 decode_for_viz=false save_latents=false`.
  Left on, a run measures video encoding -- 25.468 GB against 0.468 GB on one cell
- **this is a rerun recipe, not a reproduction**: the arm branches are local and the
  timed runs went through an unpublished profiling wrapper. The wrapper only wraps the
  same `run_planning` the command above calls, so the recipe re-creates the *run*, but
  it cannot re-create the *timings* -- instrumentation affects synchronisation, and the
  arm code is not published. Re-creating an arm means applying that one change to the
  pooled baseline, which for each change is the diff of its own pull request

## Noise floor

Two byte-identical baselines, launched independently in one submission, 3 seeds each.
Whatever separates them is the instrument.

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
- **for future work**: restate the rule on a symmetric measure, |log(arm / baseline)|, which removes the choice. That is a revised convention, not a relabelling — every floor and threshold has to be recomputed in the same measure, and this borderline cell could land either side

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
| verified | the hardware split, the CPU commitment, and the deviations above |
| **not** verified | that either caused the slowdown — one observation per slow host |
| exclusions | none. Dropping slow runs selects on the outcome, and the floor was measured under the same exposure |
| what matters | **asymmetry** — an arm meeting more slow hosts than its baseline. Flagged per arm where it occurred |

## Two runs, and why a number may not cross

| | speed and memory | objective and per-round cost |
| --- | --- | --- |
| branches | the arm branches | one instrumented branch per arm, **not published** |
| seeds | 3 | 1 |
| control | yes | none |
| status | the measurement | descriptive diagnostic |

- **why split**: the round timer measures inside the region a speed comparison measures; the launcher refuses the two modes together
- **the instrumented code is not on the remote**: it is two commits taken from a local
  measurement branch plus one hand-applied call site, so the objective and per-round
  columns are **not reproducible from this branch**. They are reported as descriptive
  diagnostics for that reason as much as for the single seed
- **hard rule**: no timing figure may be sourced from the instrumented pass. It corroborates the speed numbers and cannot revise them

## What these numbers are not

- **not patch-comparable**: different model
- **not an equivalence claim**: success rates as observed, no prespecified margin, no paired test
- **not co-located**: both control arms ran in one submission, but placement is the scheduler's; the floor includes whatever placement contributed
- **single seed** for the objective and per-round columns: 50 episodes is not seed replication
