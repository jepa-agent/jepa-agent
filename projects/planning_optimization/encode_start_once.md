# Encode the starting observation once per plan

**Change**: each replan encodes the episode's starting observation once and reuses
it for every candidate, instead of copying the pixels per candidate and encoding
all the copies. The candidates are identical at that point.

**Result**: faster everywhere, success identical to `main` at every seed. **No
success-rate downside found** — but see the +16 MB, the non-exact closed loop output, and
GD's unanalysed numerical agreement below.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `closed loop` allows up to 20
replans with 5 env steps per executed replan; `open loop` is 1 replan, 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 22.10 (**−5.1%**) | +16 MB |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72, identical | 2.88 → 2.81 (−2.3%) | +16 MB |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.13 (**−5.0%**) | +16 MB |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 2.77 (−2.6%) | +16 MB |

- **success is identical, not merely close**: same rate in all four cells at every
  seed, and the same per-replan `n_active` sequence
- **CEM gains more than GD**: CEM scores 200 candidates per replan, so the removed
  repeat-encoding is a bigger share; a GD replan is ~8x cheaper to begin with
- **+16 MB**: most likely the cached encoding, which is held for the length of a plan;
  the cause is not measured

![latent-entry rollout, patch encoder](assets/patch_encode_once.png)

*The table above, plotted: seconds per episode-replan on a log scale, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
latent-entry rollout. Memory is not plotted: this document reports it as a
+16 MB delta rather than an absolute. The success panel is descriptive; three seeds do not
support reading a few points as a result.*

### How much work each cell actually does

What the unchanged baseline costs, and what this timing metric does and does not
support, are in [measurement_protocol.md](measurement_protocol.md) -- including
why a replan is not a fixed cost and why GD per-unit figures are not reliable speed
evidence. The table below gives this change's workload against that baseline.

| Cell | episode-replans, `main` → this | total planning, `main` → this |
| --- | --- | --- |
| closed loop, CEM | 386 → 386 | 149.9 → 142.3 min |
| closed loop, GD | 492 → 492 | 23.6 → 23.0 min |
| open loop, CEM | 50 → 50 | 19.4 → 18.4 min |
| open loop, GD | 50 → 50 | 2.4 → 2.3 min |

- **the totals are workload-matched**: both arms plan the same number of
  episode-replans in every cell, so each total compares the same amount of planning

## The same change on the pooled encoder

This section uses a second model, which encodes each frame as 1 token instead of 196. Protocol, floor, caveats and the
definition of "baseline" in this section -- which is the unchanged pooled arm,
not `main` -- and how to re-run: [measurement_protocol.md](measurement_protocol.md). This row compares the
baseline against the latent-entry rollout, both at the same commit, with no flag.
Each cell is 3 seeds on an A100, and the timings include the first, cold call.

![latent-entry rollout against baseline](assets/pooled_encode_once.png)

*The table below, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against latent-entry rollout, for all four cells. Dots on the
success panel are the three individual seeds: that panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | s/episode off → on | speed | peak GB off → on | success off → on |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → **0.1824** | **7.16x** | 1.070 → **0.500** | 0.520 → 0.553 |
| open loop, CEM | 1.3387 → **0.2072** | **6.46x** | 1.070 → **0.500** | 0.193 → 0.193 |
| closed loop, GD | 0.1664 → 0.1405 | 1.18x | 0.509 → 0.508 | 0.567 → 0.567 |
| open loop, GD | 0.1282 → 0.1252 | inside floor | 0.509 → 0.500 | 0.207 → 0.207 |

- **the CEM cells gain most**: 7.16x and 6.46x faster, peak memory 1.070 → 0.500 GB
- **open loop + GD**: 1.02x sits inside that cell's 9.95% floor; not a result
- **placement caveat**: open loop + CEM met the 64-CPU host on 2 of 3 runs against the baseline's 0, if host placement affects timing, that imbalance may confound this cell; direction and size were not established

### Objective agreement, instrumented pass

In one seed, the recorded objective was bitwise equal in two of four cells:

| cell | baseline | this arm | |
| --- | --- | --- | --- |
| closed loop, GD | 3.466982364654541 | 3.466982364654541 | **bitwise equal** |
| open loop, GD | 25.09705352783203 | 25.09705352783203 | **bitwise equal** |
| closed loop, CEM | 0.13651 | 0.12354 | differs ~10% |
| open loop, CEM | 0.39905 | 0.40043 | differs ~0.3% |

- **what it adds**: the recorded scalar objective was bitwise equal in these runs. That does not establish equivalent trajectories, episode-level outcomes, or general equivalence
- **scope**: 2 cells, 1 seed, no control — an observation about these runs, not equivalence
- **the CEM-cell mismatch**: material, not rounding, and unexplained. Random draw order remains an untested possible cause

### Corroboration from the instrumented pass

A separate untimed, instrumented run measured the per-round cost. It is
single-seed and uncontrolled, so it corroborates the table above and cannot revise it.
These values are descriptive: do not use them to compare changes or to revise the
controlled timing result.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 7.16x | 7.43x |
| closed loop, GD | 1.18x | 1.03x |
| open loop, CEM | 6.46x | 6.73x |
| open loop, GD | 1.02x | 1.25x |

## Numerical agreement (measured with CEM only)

- **open loop**: exact
- **closed loop**: not exact — mean final `state_dist` 86.3157 vs 87.3060, relative 1.1e-02.
  **These two are seed 100 alone**, at full precision, which is where the trace
  below was done; the metrics table further down gives three-seed means and so
  carries different values
- **cause, traced**: the encoder's output depends on how many images are encoded
  together. Batch 7–50 match batch 200 exactly; **batch 4 does not**. Padding a
  batch of 4 up to 200 and slicing back reproduces the old result exactly, which
  makes batch shape the cause rather than a correlate
- **who is affected**: only the 4 episodes that never succeed, over the last ten
  replans, where the active set has shrunk to 4
- **ruled out**: no batch-statistics normalisation layer is active, the model is in
  eval mode, and the rollout is unchanged under a deliberately awkward memory layout
- **GD**: success and `n_active` are unchanged, but its numerical agreement was not
  separately analysed — nothing above covers it

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.33 | 44.99 → 42.68 | 0.084 → 0.084 | 13.79 → 13.71 GB |
| closed loop, GD | 50.86 → 50.86 | 0.707 → 0.691 | 1.218 → 1.218 | 46.57 → 46.57 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 110.7 | 0.170 → 0.170 | 13.79 → 13.71 GB |
| open loop, GD | 47.10 → 47.10 | 1.423 → 1.386 | 13.053 → 13.053 | 46.57 → 46.57 GB |

- **the optimiser's work looks unchanged at this resolution**: final planning loss
  matches to three decimals everywhere and `state_dist` matches to two except
  closed loop + CEM, which moves 78.68 → 78.33 — the already-failed episodes whose drift is
  traced above. Matching a rounded table is not exactness
- **`Peak memory` and `peak reserved` measure different things**: `Peak memory` is the
  most GPU memory held by live tensors during planning (`torch.cuda.max_memory_allocated()`);
  `peak reserved` is the most the allocator held, including freed memory it keeps cached
  (`torch.cuda.max_memory_reserved()`). The +16 MB is the first. The second can fall while
  the first rises, as in the CEM cells here (13.79 → 13.71 GB)

### How stable are the timings?

**Re-run agreement** — the same arm, loop, planner, precision and seed, run again
as a separate job on a different node. Six such pairs exist across the grid.

| | |
|---|---|
| Largest observed difference in `s / episode-replan` | **0.089%** (median 0.047%) over 6 pairs |
| How the pairs were chosen | matched on arm, loop, planner, precision and seed, then **filtered to those whose outputs came out bit-identical** |
| Why that matters | that second filter is a **selection**, so this figure is optimistic: any pair that diverged for any reason was dropped. It is the largest difference among six surviving CEM pairs, not a bound; further re-runs could exceed it |
| Coverage | all six are CEM cells. GD re-run agreement is **not measured at all**, and GD's cross-seed spread is wider, so it may well be worse |

**Cross-seed consistency** — the three seeds are three different workloads, so the
spread below mixes workload variation with timing noise. It is not repeatability.

| Cell | `main` per seed | this change per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 22.106/22.090/22.095 | 0.1% / 0.0% | −5.1% |
| closed loop, GD | 2.882/2.874/2.870 | 2.818/2.804/2.803 | 0.2% / 0.3% | −2.3% |
| open loop, CEM | 23.313/23.295/23.292 | 22.116/22.193/22.093 | 0.0% / 0.2% | −5.0% |
| open loop, GD | 2.835/2.853/2.849 | 2.788/2.763/2.764 | 0.3% / 0.5% | −2.6% |

- **the gains sit well above the observed re-run differences** — the smallest,
  2.3% for closed loop + GD, is about 26x the 0.089% largest difference seen among the six
  CEM pairs — but that figure is a selected maximum from CEM cells and GD's own
  re-run agreement is unmeasured. Treat the ~2% GD numbers as consistent and
  directionally clear, not tightly bounded

- **separately**: the synchronised-clock cross-check differed from these figures
  by up to 1.5 percentage points. Its direction was not shown to be systematic, so
  treat it as a potential measurement error of that size sitting on top of the
  dispersion above — it matters most for the smallest gains

## What the timing metric counts

What `s / episode-replan` measures, why dividing by `n_active` does not make arms with
different retirement patterns strictly speed-comparable, how much of the run the timer
covers, and the unsynchronised-GPU caveat: see **What `s / episode-replan` supports**
in [measurement_protocol.md](measurement_protocol.md). The batch-shape finding below is
the documented case of batch size changing kernel output.

## Reference values, and what they are not

- the ± figures come from an **unpaired** two-proportion formula (1.96 SE at n=150):
  0.061 closed loop + CEM, 0.100 closed loop + GD, 0.104 and 0.113 open loop
- the comparison is structurally **paired** — a seed gives both arms the same
  episodes — but no per-episode outcomes are logged, so the within-pair covariance
  is unknown and these values do not describe this design's sensitivity
- they are an arithmetic yardstick, not a test and not a claim of equivalence.
  Here it hardly matters: every delta is exactly 0.000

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
| Commits compared | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) (`main`; every bare `main` in this document is that commit) against [`4239510`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/4239510e4e83efcb25cb233a98f65bf9b7592546) — *Encode the starting frames once per plan, not once per candidate*. These rows describe that commit; later code may differ |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`), or the run measures video generation |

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
