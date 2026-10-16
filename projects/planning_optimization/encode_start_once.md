# Single start encoding per plan

Each replan encodes the episode's starting observation once and reuses the encoding
for every candidate. The unchanged code in `main` copies the pixels for each
candidate and encodes all the copies, although the candidates are identical at that
point. The plots and tables call this arm the latent-entry rollout.

Planning is faster in every cell, and success is identical to `main` at every seed. No
downside in success rate was found. Three limits apply, and each is covered below.
Peak memory rises by 16 MB, closed-loop output is not exactly equal to `main`, and the
numerical agreement of GD was not analysed.

## Patch-encoder results

Each cell runs seeds 100, 101 and 102 with 50 episodes each, so 150 episodes are
pooled per cell. Closed loop allows up to 20 replans with 5 env steps per executed
replan. Open loop is 1 replan of 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 22.10 (**−5.1%**) | +16 MB |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72, identical | 2.88 → 2.81 (−2.3%) | +16 MB |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.13 (**−5.0%**) | +16 MB |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 2.77 (−2.6%) | +16 MB |

Success is identical, not merely close. All four cells have the same rate at every
seed, and the same per-replan `n_active` sequence.

CEM gains more than GD. CEM scores 200 candidates per replan, so the repeated encoding
that the change removes is a bigger share of its work. A GD replan is about 8x cheaper
to begin with.

The extra 16 MB is most likely the cached encoding, which is held for the length of a
plan. The cause is not measured.

![latent-entry rollout, patch encoder](assets/patch_encode_once.png)

*The table above, plotted: seconds per episode-replan on a log scale, and mean success
rate with the three individual seeds as dots. Patch encoder, `main` against the
latent-entry rollout. Memory is not plotted, because this page reports it as a +16 MB
delta and not as an absolute value. The success panel is descriptive, and three seeds
do not support reading a few points as a result.*

### Workload per cell

The cost of the unchanged baseline, and what this timing metric does and does not
support, are in [measurement_protocol.md](measurement_protocol.md). That page also
explains why a replan is not a fixed cost and when GD per-unit figures compare
cleanly. The table below gives this change's workload against that baseline.

| Cell | episode-replans, `main` → this | total planning, `main` → this |
| --- | --- | --- |
| closed loop, CEM | 386 → 386 | 149.9 → 142.3 min |
| closed loop, GD | 492 → 492 | 23.6 → 23.0 min |
| open loop, CEM | 50 → 50 | 19.4 → 18.4 min |
| open loop, GD | 50 → 50 | 2.4 → 2.3 min |

The totals are workload-matched. Both arms plan the same number of episode-replans in
every cell, so each total compares the same amount of planning.

## Pooled-encoder results

This section uses a second model, which encodes each frame as 1 token instead of 196.
Here "baseline" means the unchanged pooled arm, not `main`.
[measurement_protocol.md](measurement_protocol.md) gives the protocol, the noise
floor, the caveats and the re-run commands. The comparison is the baseline against the
latent-entry rollout, both at the same commit and with no flag. Each cell is 3 seeds
on an A100, and the timings include the first, cold call.

![latent-entry rollout against baseline](assets/pooled_encode_once.png)

*The table below, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against the latent-entry rollout, for all four cells.
Dots on the success panel are the three individual seeds. That panel is descriptive,
and the design does not support reading a few points of difference as a result. 3
seeds, A100.*

| cell | s/episode off → on | speed | peak GB off → on | success off → on |
| --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → **0.1824** | **7.16x** | 1.070 → **0.500** | 0.520 → 0.553 |
| open loop, CEM | 1.3387 → **0.2072** | **6.46x** | 1.070 → **0.500** | 0.193 → 0.193 |
| closed loop, GD | 0.1664 → 0.1405 | 1.18x | 0.509 → 0.508 | 0.567 → 0.567 |
| open loop, GD | 0.1282 → 0.1252 | inside floor | 0.509 → 0.500 | 0.207 → 0.207 |

The CEM cells gain the most. They run 7.16x and 6.46x faster, and peak memory falls
from 1.070 to 0.500 GB. Open loop with GD speeds up by 1.02x, which sits inside that
cell's 9.95% floor, so it is not a result.

Open loop with CEM carries a placement caveat. It met the 64-CPU host on 2 of 3 runs,
against 0 for the baseline. If host placement affects timing, that imbalance may
confound this cell. Its direction and size were not established.

### Objective agreement

In one seed of the instrumented pass, the recorded objective was bitwise equal in two
of four cells.

| cell | baseline | this arm | |
| --- | --- | --- | --- |
| closed loop, GD | 3.466982364654541 | 3.466982364654541 | **bitwise equal** |
| open loop, GD | 25.09705352783203 | 25.09705352783203 | **bitwise equal** |
| closed loop, CEM | 0.13651 | 0.12354 | differs ~10% |
| open loop, CEM | 0.39905 | 0.40043 | differs ~0.3% |

Bitwise equality of the recorded scalar objective does not establish equivalent
trajectories, equivalent episode-level outcomes or general equivalence. It covers 2
cells and 1 seed with no control, so it is an observation about these runs. The
mismatch in the CEM cells is material, not rounding, and it is unexplained. The order
of random draws remains a possible cause that was not tested.

### Instrumented pass

A separate untimed, instrumented run measured the cost of each optimisation round. It
is single-seed and has no control, so it corroborates the table above and cannot revise
it. Do not use these values to compare changes.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 7.16x | 7.43x |
| closed loop, GD | 1.18x | 1.03x |
| open loop, CEM | 6.46x | 6.73x |
| open loop, GD | 1.02x | 1.25x |

## Numerical agreement with CEM

Numerical agreement was measured with CEM only. In open loop the output is exact. In
closed loop it is not exact. Mean final `state_dist` is 86.3157 against 87.3060, a
relative difference of 1.1e-02. **These two values are seed 100 alone**, at full
precision, which is where the trace below was done. The metrics table further down
gives three-seed means, so it carries different values.

The trace found the cause. The encoder's output depends on how many images are
encoded together. Batches of 7 to 50 match a batch of 200 exactly, but **a batch of 4
does not**. Padding a batch of 4 up to 200 and slicing it back reproduces the old
result exactly, which makes batch shape the cause and not a correlate.

Only the 4 episodes that never succeed are affected, over the last ten replans, where
the active set has shrunk to 4. Three other explanations were ruled out. No
batch-statistics normalisation layer is active, the model is in eval mode, and the
rollout is unchanged under a deliberately awkward memory layout.

With GD, success and `n_active` are unchanged. Its numerical agreement was not
analysed separately, and nothing in this section covers it.

## Other logged metrics

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.33 | 44.99 → 42.68 | 0.084 → 0.084 | 13.79 → 13.71 GB |
| closed loop, GD | 50.86 → 50.86 | 0.707 → 0.691 | 1.218 → 1.218 | 46.57 → 46.57 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 110.7 | 0.170 → 0.170 | 13.79 → 13.71 GB |
| open loop, GD | 47.10 → 47.10 | 1.423 → 1.386 | 13.053 → 13.053 | 46.57 → 46.57 GB |

The optimiser's work looks unchanged at this resolution. Final planning loss matches
to three decimals everywhere. `state_dist` matches to two decimals except in closed
loop with CEM, which moves from 78.68 to 78.33. Those are the already-failed episodes
whose drift is traced above. Matching a rounded table does not show exactness.

Peak memory and peak reserved measure different things. Peak memory is the most GPU
memory held by live tensors during planning, from `torch.cuda.max_memory_allocated()`.
Peak reserved is the most the allocator held, including freed memory it keeps cached,
from `torch.cuda.max_memory_reserved()`. The +16 MB is peak memory. Peak reserved can
fall while peak memory rises, as in the CEM cells here, where it goes from 13.79 to
13.71 GB.

### Timing stability

**Re-run agreement** compares the same arm, loop, planner, precision and seed, run
again as a separate job on a different node. Six such pairs exist across the grid.

| | |
|---|---|
| Largest observed difference in `s / episode-replan` | **0.089%** (median 0.047%) over 6 pairs |
| How the pairs were chosen | matched on arm, loop, planner, precision and seed, then **filtered to those whose outputs came out bit-identical** |
| Why that matters | that second filter is a **selection**, so this figure is optimistic: any pair that diverged for any reason was dropped. It is the largest difference among six surviving CEM pairs, not a bound; further re-runs could exceed it |
| Coverage | all six are CEM cells. GD re-run agreement is **not measured at all**, and GD's cross-seed spread is wider, so it may well be worse |

**Cross-seed consistency** compares the three seeds. They are three different
workloads, so the spread below mixes workload variation with timing noise and does not
measure repeatability.

| Cell | `main` per seed | this change per seed | CoV | delta |
|---|---|---|---|---|
| closed loop, CEM | 23.298/23.268/23.299 | 22.106/22.090/22.095 | 0.1% / 0.0% | −5.1% |
| closed loop, GD | 2.882/2.874/2.870 | 2.818/2.804/2.803 | 0.2% / 0.3% | −2.3% |
| open loop, CEM | 23.313/23.295/23.292 | 22.116/22.193/22.093 | 0.0% / 0.2% | −5.0% |
| open loop, GD | 2.835/2.853/2.849 | 2.788/2.763/2.764 | 0.3% / 0.5% | −2.6% |

The gains sit well above the observed re-run differences. The smallest gain, 2.3% for
closed loop with GD, is about 26x the largest difference of 0.089% seen among the six
CEM pairs. That figure is a selected maximum from CEM cells, though, and GD's own
re-run agreement is unmeasured. Treat the GD gains of about 2% as consistent and
clear in direction, but not tightly bounded.

The synchronised-clock cross-check differed from these figures by up to 1.5
percentage points. Its direction was not shown to be systematic. Treat it as a
possible measurement error of that size on top of the dispersion above, which matters
most for the smallest gains.

## Timing metric

[measurement_protocol.md](measurement_protocol.md) defines `s / episode-replan`. It
also explains why dividing by `n_active` does not make arms with different retirement
patterns strictly speed-comparable, how much of the run the timer covers, and why the
timer does not synchronise the GPU. The batch-shape finding on this page is the
documented case of batch size changing kernel output.

## Reference intervals

The ± figures come from an **unpaired** two-proportion formula, 1.96 SE at n=150. They
are 0.061 for closed loop with CEM, 0.100 for closed loop with GD, and 0.104 and 0.113
for open loop.

The comparison is structurally **paired**, because a seed gives both arms the same
episodes. No per-episode outcomes are logged, though, so the within-pair covariance is
unknown and these values do not describe this design's sensitivity. They are an
arithmetic yardstick, not a test and not a claim of equivalence. Here that hardly
matters, because every delta is exactly 0.000.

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

## Re-run commands

Run every cell at seeds 100, 101 and 102, at each of the two commits in Setup, then
pool the results. One seed reproduces one column only. This command runs closed loop
with CEM at seed 100.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<.../dinowm_checkpoints/converted/pusht_wm.pt> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

For open loop, use `--config-name=plan_cem` with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

For GD, use `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
+planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
`--config-name=plan_gd` for open loop.
