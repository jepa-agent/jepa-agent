# Fused attention

In evaluation and planning, the world-model predictor computes attention with one
call to PyTorch's fused scaled dot-product attention (SDPA). It replaces four
hand-written steps that compute the scores, apply the mask, normalise and weight the
values. The maths is the same, and only the execution changes. Training keeps the
hand-written steps, because the fused kernel under bf16 collapses stop-gradient
training (issue #135).
Every performance measurement on this page is from planning.

On the patch encoder, planning takes about a third less time and roughly half to
two-thirds less memory in every cell. Pooled success is unchanged in three of four
cells. Closed loop with GD moves from 0.567 to 0.553.

## Patch-encoder results

Each cell runs seeds 100, 101 and 102 with 50 episodes each, so 150 episodes are
pooled per cell. **All cells below run at full precision (fp32)**, the precision at
which this change is measured throughout. Closed loop allows up to 20 replans with 5
env steps per executed replan. Open loop is 1 replan of 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 15.90 (**−31.7%**) | 13.2 → 4.0 GB (**−69.3%**) |
| closed loop, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → 0.80/0.68/0.72 | 2.88 → 1.91 (**−33.6%**) | 44.1 → 20.9 GB (**−52.6%**) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 15.94 (**−31.6%**) | 13.2 → 4.0 GB (**−69.4%**) |
| open loop, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 1.88 (**−33.9%**) | 44.1 → 20.9 GB (**−52.6%**) |

Memory is the larger gain. GD's peak drops from 44.1 to 20.9 GB, which frees about 23
GB, and CEM's drops from 13.2 to 4.0 GB. Both arms already fit the 80 GB card, so
nothing was failing before. The change gives headroom for more candidates, or room to
run on a smaller card.

Closed loop with GD is the only cell whose per-seed success differs. The seeds move in
both directions, from 0.78/0.70/0.72 to 0.80/0.68/0.72, and pool to the same rate. The
other three cells match seed for seed. The saving also holds in open loop, which never
replans, so it does not come from the replanning loop.

![fused attention, patch encoder](assets/patch_sdpa.png)

*The table above, plotted: seconds per episode-replan on a log scale, peak memory, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
fused attention. The success panel is descriptive, and three seeds do not support
reading a few points as a result.*

### Workload per cell

The cost of the unchanged baseline, and what this timing metric does and does not
support, are in [measurement_protocol.md](measurement_protocol.md). That page also
explains why a replan is not a fixed cost and when GD per-unit figures compare
cleanly. The table below gives this change's workload against that baseline.

| Cell | episode-replans, `main` → this | total planning, `main` → this |
| --- | --- | --- |
| closed loop, CEM | 386 → 386 | 149.9 → 102.4 min |
| closed loop, GD | 492 → 489 | 23.6 → 15.6 min |
| open loop, CEM | 50 → 50 | 19.4 → 13.3 min |
| open loop, GD | 50 → 50 | 2.4 → 1.6 min |

Closed loop with GD is not workload-matched. The change moves the per-seed outcomes
there from 0.78/0.70/0.72 to 0.80/0.68/0.72, even though the three-seed mean is
unchanged, so the two arms plan different numbers of episode-replans. Read that row's
total as cost, not as a speed comparison. The other three cells match exactly.

## Pooled-encoder results

This section uses a second model, which encodes each frame as 1 token instead of 196.
Here "baseline" means the unchanged pooled arm, not `main`.
[measurement_protocol.md](measurement_protocol.md) gives the protocol, the noise
floor, the caveats and the re-run commands. The comparison is the baseline against
fused attention, both at the same commit and with no flag. Each cell is 3 seeds on an
A100, and the timings include the first, cold call.

![fused attention against baseline](assets/pooled_sdpa.png)

*The table below, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against fused attention, for all four cells. Dots on the
success panel are the three individual seeds. That panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | s/episode off → on | speed | worst pair | threshold (2x) | verdict |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → 1.3384 | 0.98x | 0.26% | 0.52% | outside the floor |
| open loop, CEM | 1.3387 → 1.3485 | 0.99x | 0.61% | 1.22% | marginal |
| closed loop, GD | 0.1664 → **0.1269** | **1.31x** | 3.00% | 6.00% | outside the floor |
| open loop, GD | 0.1282 → **0.1058** | **1.21x** | 9.95% | 19.9% | marginal |

Peak memory is unchanged, at 1.070 GB in the CEM cells and 0.509 GB in the GD cells.
Success is unchanged except in closed loop with GD, which moves from 0.567 to 0.553.

### Verdicts by planner

With CEM the change is a small slowdown, not a null result. Closed loop with CEM is
2.4% slower, which clears its 0.52% threshold, twice the 0.26% worst pair. Open loop
with CEM is 0.73% slower. That clears its 0.61% worst pair but not the 1.22%
threshold, so it is marginal.

With GD, closed loop is faster by a margin outside its floor. Open loop at 1.21x is
marginal, and its effect falls on either side of the threshold depending on the ratio
orientation. This split by planner is the clearest in the pooled grid, and the patch
measurements did not show it.

Token count is context here, not a cause. This predictor attends over 3 tokens,
against 588 on the patch encoder, which is consistent with the CEM result. It does not
account for the GD result, because both planners see the same 3 tokens. Neither
result is explained here.

### Instrumented pass

A separate untimed, instrumented run measured the cost of each optimisation round. It
is single-seed and has no control, so it corroborates the table above and cannot revise
it. Do not use these values to compare changes.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 0.98x | 0.98x |
| closed loop, GD | 1.31x | 1.17x |
| open loop, CEM | 0.99x | 1.00x |
| open loop, GD | 1.21x | 1.40x |

## Kernel selection

PyTorch 2.13 has no call that reports which attention backend it would pick. The
backend was therefore measured, not inferred. A predictor-sized attention call is
profiled, and the backend is identified from the GPU op that executes. The check
refuses to report when it finds zero matches or several. The memory-efficient
implementation runs at both precisions.

## Kernel agreement

This kernel-level measurement is separate from the planning figures, and the two are
easy to confuse. At full precision, the fused and manual outputs differ by at most
**1.2e-07** in eval mode. This is the maximum over the tensors that
`test_fused_attention_matches_the_manual_computation` exercises, not a guaranteed
bound.

The figure covers fp32 only. In bf16 the same comparison gives about **3.4e-03**,
roughly 28,000x larger, so the fp32 figure says nothing about reduced precision. Both
values are recorded in `CHANGELOG.md` and in that test's docstring.

### Kernel error and planning success

A numerical difference at the kernel does not show whether plans get worse, so this was
measured directly. Both arms ran on one branch that carries this change and reduced
precision, so precision is the only difference between them. A comparison against a
branch without reduced precision would confound precision with the code difference
between two branches. The runs are closed loop with 50 episodes, paired within seed. A
test asserts that bf16 reaches the fused kernel and not the math fallback, so these
rows describe the fused path.

| planner | full precision | reduced precision | paired change |
| --- | --- | --- | --- |
| CEM | 0.94 / 0.94 / 0.88 | 0.94 / 0.98 / 0.88 | **+0.013** |
| GD | 0.78 / 0.72 / 0.70 | 0.66 / 0.68 / 0.66 | **-0.067** |

Success rate at seeds 100 / 101 / 102.

CEM shows no degradation. It is identical at two seeds and four points higher at the
third. GD is lower in all three seed pairs, by 12, 4 and 4 points, for a paired mean
of **-6.7**.

The GD result is consistent but unresolved. The estimand is the paired mean, not the
individual deltas. Three pairs that all fall the same way are suggestive and no more,
since a two-sided sign test on three pairs gives 0.25 whatever the sizes. No
episode-level paired analysis was run, because it would need matching episode
identities first.

This result is not independent of the [reduced-precision write-up](reduced_precision.md),
which reports the same direction for GD on its own. It is consistent with that write-up.
It does not test whether fused attention changes the effect, because the table has no
unfused arm. For context on speed, a run takes 99 -> 25 min with CEM and 16 -> 5 min
with GD, so the reduced-precision speedup survives the kernel change.

## Planner output agreement

The table gives the relative difference in mean final `state_dist` against `main`.

| Planner | How it uses the model | open loop | closed loop |
|---|---|---|---|
| CEM | forward only | 1.5e-08 | 1.7e-09 |
| GD | differentiates through it | **5.3e-03** | **2.9e-02** |

With CEM the mean agrees to six decimal places, at 37.905530 in open loop and 87.306023
in closed loop. The outputs are close but not identical, since the relative difference
is small and nonzero. **These figures are seed 100 alone.** The metrics table below
reports three-seed means, which is why its numbers differ.

With GD the mean differs in the first decimal. The gap grows about 5x under closed loop,
which allows up to twenty replans instead of one.

A likely reason, not tested, is the way each planner uses the model. CEM only runs the
model forward, and a difference this small did not reorder its candidate ranking in
these runs. GD differentiates through the model 100 times per plan, so the difference
enters every step. The cause could be the fused kernel's derivative, or forward
differences that propagate into the gradients, and this is **not tested**. Separating
them needs a controlled forward and backward comparison at fixed inputs. A shortened
planner run would not do it, because a different forward changes the inputs of the
backward pass.

Pooled GD success did not worsen. It stays at 0.733 in closed loop and 0.533 in open
loop, although per seed it moves both ways under closed loop. This section is about
agreement, not about planning quality.

## Other logged metrics

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → 78.68 | 44.99 → 30.71 | 0.084 → 0.084 | 13.79 → 4.46 GB |
| closed loop, GD | 50.86 → 52.68 | 0.707 → 0.467 | 1.218 → 1.239 | 46.57 → 21.33 GB |
| open loop, CEM | 42.71 → 42.71 | 116.5 → 79.7 | 0.170 → 0.170 | 13.79 → 4.46 GB |
| open loop, GD | 47.10 → 47.24 | 1.423 → 0.940 | 13.053 → 12.883 | 46.57 → 21.32 GB |

CEM matches to the precision shown on every quality metric. The table is rounded, so
this is agreement at that resolution, not exactness. GD moves slightly in both
directions, with `state_dist` worse and the final loss better in open loop. That is
consistent with the numerical divergence above, not with a trend in quality. Reserved
memory falls as far as allocated memory does, so the saving is real and not an
artefact of the allocator.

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
| closed loop, CEM | 23.298/23.268/23.299 | 15.901/15.896/15.895 | 0.1% / 0.0% | −31.7% |
| closed loop, GD | 2.882/2.874/2.870 | 1.907/1.917/1.901 | 0.2% / 0.4% | −33.6% |
| open loop, CEM | 23.313/23.295/23.292 | 15.909/15.909/15.988 | 0.0% / 0.3% | −31.6% |
| open loop, GD | 2.835/2.853/2.849 | 1.867/1.886/1.887 | 0.3% / 0.6% | −33.9% |

The effect is far larger than both quantities. It is about 32%, against a largest
observed re-run difference of 0.089% and a cross-seed spread of at most 0.6%. Both
figures are optimistic, and the effect is still far from them.

The synchronised-clock cross-check differed from these figures by up to 1.5
percentage points. Its direction was not shown to be systematic. Treat it as a
possible measurement error of that size on top of the dispersion above, which matters
most for the smallest gains.

## Timing metric

[measurement_protocol.md](measurement_protocol.md) defines `s / episode-replan`. It
also explains why dividing by `n_active` does not make arms with different retirement
patterns strictly speed-comparable, how much of the run the timer covers, and why the
timer does not synchronise the GPU.

## Reference intervals

The ± figures come from an **unpaired** two-proportion formula, 1.96 SE at n=150. They
are 0.061 for closed loop with CEM, 0.100 for closed loop with GD, and 0.104 and 0.113
for open loop.

The comparison is structurally **paired**, because a seed gives both arms the same
episodes. No per-episode outcomes are logged, though, so the within-pair covariance is
unknown and these values do not describe this design's sensitivity. They are an
arithmetic yardstick, not a test and not a claim of equivalence. All four deltas are
0.000.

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
| Commits compared | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) (`main`; every bare `main` in this document is that commit) against [`47f747d`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/47f747d11a3d07c071a3be43f849cc186c8ba10d) — *Use the fused attention kernel in the predictor*. These rows describe that commit; later code may differ |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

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
  '~planner.action_noise' '~planner.sample_type' '~planner.lr' \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

The three `~planner.*` deletions are required at those commits. There `plan_mpc`
carries a GD-shaped planner block, so `action_noise`, `sample_type` and `lr` survive
the `planner=cem` group swap and reach the CEM planner, which rejects them. Code
that includes commit 96a140d does not have these keys, so leave the deletions out
there.

For open loop, use `--config-name=plan_cem` with `max_replans=1
agent.n_taken_env_steps=25 objective=last`.

For GD, use `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
+planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
`--config-name=plan_gd` for open loop.

The timing metric `s / episode-replan` is `t_act_s` summed over replans, divided by
`n_active` summed over the same replans. Both are in `per_iter_logs.json`.
