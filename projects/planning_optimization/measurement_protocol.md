# Pooled encoder: measurement protocol, noise floor and machine variation

Each change's own write-up carries a `The same change on the pooled encoder` section.
Everything common to all four is here, so a correction lands once.

- **different model, not a setting**: 1 token per frame; the patch encoder keeps 196
- **comparable to**: the pooled baseline and the other pooled arms, nothing else
- **never compare**: a pooled number against a patch number in the same document

## What was run

| | |
| --- | --- |
| grid | 5 arms x {closed loop, open loop} x {CEM, GD} = 20 cells |
| seeds | 100 / 101 / 102, 50 episodes each |
| accelerator | A100 80GB, all cells |
| checkpoint | one, pinned by digest, verified per cell |
| closed loop | 20 replans x 5 env steps, staged objective |
| open loop | 1 replan x 25 env steps, terminal objective |

- **objective differs by loop on purpose**: matches the original protocol. An earlier attempt ran open loop against the staged objective and was discarded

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
