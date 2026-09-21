# Reduced-precision planning

**Change**: planning rollouts can opt in to bf16 autocast for the world model's
arithmetic. Off by default; training untouched.

**Result**: the biggest time saving of any change measured — roughly half —
but **unlike encode-once and fused attention it is not a free win**. Read the
caveats before switching it on.

> **Measured in isolation.** Earlier figures on this branch came from four changes
> stacked together and cannot be decomposed per change. The branch now carries
> this change alone against unmodified `main`; the old numbers do not carry over.

## Caveats — why this is not a free win

- **success moves down in three of four cells**: pooled deltas −0.007, −0.033,
  +0.000, −0.020. Every absolute value is under its cell's reference value, but
  **three of four are negative and none is positive.** This is the only one of the
  four changes with that pattern
- **the single-seed screen was worse still**: at seed 100 the deltas were 0.00,
  −0.08, −0.02, −0.08. Three seeds shrink the pattern — plan-once/CEM reaches
  exactly +0.000 — but MPC/CEM, MPC/GD and plan-once/GD stay negative
- **peak memory RISES**, 4.0% CEM (+0.5 GB) and 9.8% GD (+4.3 GB). The increase
  is measured; the cause is **not traced**. A plausible explanation is bf16 copies
  living alongside the fp32 values they were cast from, but autocast does not
  cache every value that way, and the two increases differ by more than a common
  cast cache would suggest. Treat it as unexplained. Either way, anyone enabling
  this for a memory saving will not get one here
- **numerical agreement degrades sharply**: the tensor-level attention comparison
  is ~1.2e-07 at full precision and **~3.4e-03 under bf16**, roughly 28,000x
  larger. A full-precision agreement figure must not be read as covering bf16
- **the fp32 objective cast does not undo this**: latents arrive already rounded,
  so casting them back cannot recover what they lost. It only keeps the
  objective's own reduction and ranking off bf16
- **untested at other scales**: one checkpoint, one env, one card

## When to use it

Offered as an **opt-in option**, off by default. It buys time and costs elsewhere,
so the choice depends on what the run is for.

| | |
|---|---|
| **Turn it on when** | planning throughput is the bottleneck — sweeps, large evaluation batteries, many candidates per plan, anything where halving planning time changes what is feasible |
| **Leave it off when** | the run is a reported result, a baseline others will compare against, or anything where a point or two of success rate matters |
| **You gain** | 54–55% less planning time in every cell; 12.5 s off each episode-replan in MPC/CEM |
| **You pay** | success down in 3 of 4 cells (up to −0.033); peak memory **up** 4–10%; tensor-level numerical agreement ~28,000x looser |
| **Setup cost** | none — one config flag, no build step, no first-call penalty |

- **it does not trade quality uniformly**: mean final `state_dist` actually
  *improves* in MPC/CEM (78.68 → 75.54) while success dips 0.007, and worsens for
  GD (50.86 → 52.86). Success rate and distance disagree here, so "bf16 hurts
  quality" is too simple a summary
- **GD is the worse case on every quality signal**: largest success drop
  (−0.033), worse distance, and a worse final planning loss (1.218 → 1.372)

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `MPC` allows up to 20
replans with 5 env steps per executed replan; `plan-once` is 1 replan, 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.913 (−0.007) | 0.92/0.96/0.88 → 0.92/0.96/0.86 | 23.29 → 10.77 (**−53.8%**) | 13.2 → 13.7 GB (**+4.0%**) |
| MPC, GD | 0.733 → 0.700 (**−0.033**) | 0.78/0.70/0.72 → 0.70/0.68/0.72 | 2.88 → 1.30 (**−54.8%**) | 44.1 → 48.4 GB (**+9.8%**) |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → 0.66/0.68/0.76 | 23.30 → 10.79 (**−53.7%**) | 13.2 → 13.7 GB (+4.0%) |
| Plan-once, GD | 0.533 → 0.513 (−0.020) | 0.58/0.48/0.54 → 0.50/0.52/0.52 | 2.85 → 1.28 (**−55.0%**) | 44.1 → 48.4 GB (+9.8%) |

- **largest absolute saving of any cell**: 12.5 s off each episode-replan in
  MPC/CEM (23.29 → 10.77)
- **mechanism**: narrower numbers do not reduce the operation count; they can raise
  throughput on hardware with reduced-precision units, which here shows up as
  roughly half the measured time
- **for scale**: the baseline's own spread across these seeds is 0.88–0.96 on
  MPC/CEM, wider than any delta in the table

### The "off" column is now measured on this branch, not assumed

The table above takes its **off** column from `main`. That only isolates autocast if
this branch is genuinely inert when the flag is off — otherwise the deltas carry every
other difference between the two commits. That was **asserted** before and is now
**measured**: the same checkout was re-run at `planner.precision=fp32`, three seeds.

| closed-loop cell | `main` baseline | this branch at fp32 |
|---|---|---|
| CEM success | 0.920 | **0.920** |
| CEM s / episode-replan | 23.29 | **23.30** |
| CEM peak memory | 13.2 GB | **13.2 GB** |
| GD success | 0.733 | **0.733** |
| GD s / episode-replan | 2.88 | **2.88** |
| GD peak memory | 44.1 GB | **44.1 GB** |

- **the deltas are attributable to the flag**: with the flag off this branch matches `main`
  on every closed-loop figure, to within rounding and run-to-run variation, so the −53.8%
  and −0.007 are autocast's rather than the branch's
- **a descendant branch agrees**: the whole-model-cast branch — which is *this* branch plus
  one commit, so **not an independent implementation** — also returns the same success rates
  to three decimals and the same times to within 0.3% at fp32. That is cross-branch
  reproducibility of the control, and no more than that
- **scope**: the control was run **closed-loop only**. The two plan-once rows still rest
  on the `main` comparison. The same inertness argument applies to them and now has
  closed-loop evidence behind it, but it is an argument, not a measurement of those cells

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| MPC, CEM | 78.68 → **75.54** | 44.99 → 21.02 | 0.084 → 0.074 | 13.79 → 14.04 GB |
| MPC, GD | 50.86 → 52.86 | 0.707 → 0.336 | 1.218 → **1.372** | 46.57 → 50.62 GB |
| Plan-once, CEM | 42.71 → 42.69 | 116.5 → 54.0 | 0.170 → 0.171 | 13.79 → 14.04 GB |
| Plan-once, GD | 47.10 → 50.02 | 1.423 → 0.640 | 13.053 → 13.935 | 46.57 → 50.62 GB |

- **the picture is planner-dependent, not uniformly negative**: MPC/CEM improves
  on both distance (78.68 → 75.54) and final loss (0.084 → 0.074), while
  plan-once/CEM splits — distance slightly better (42.71 → 42.69), final loss
  slightly worse (0.170 → 0.171) — and both GD cells worsen on both
- **reserved memory rises too** (13.79 → 14.04, 46.57 → 50.62 GB), so the increase
  is not just allocator fragmentation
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

| Cell | off, per seed | on, per seed | CoV | delta |
|---|---|---|---|---|
| MPC, CEM | 23.298/23.268/23.299 | 10.766/10.774/10.764 | 0.1% / 0.0% | −53.8% |
| MPC, GD | 2.882/2.874/2.870 | 1.296/1.298/1.301 | 0.2% / 0.2% | −54.8% |
| Plan-once, CEM | 23.313/23.295/23.292 | 10.794/10.787/10.796 | 0.0% / 0.0% | −53.7% |
| Plan-once, GD | 2.835/2.853/2.849 | 1.275/1.294/1.269 | 0.3% / 1.0% | −55.0% |

- **the time saving is not in doubt**: ~54% against the 0.089% largest observed
  re-run difference and at most 1.0% cross-seed spread. The uncertainty in this
  change is all on the success side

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
  efficiency and fixed-overhead amortisation. The encode-once batch-shape finding
  shows batch size can even change kernel output. Exact speed attribution would
  need matching `n_active` trajectories, or timings conditioned on batch size
- **it covers almost the whole run anyway**: planning is 98–99.8% of wall time in
  every MPC cell and 85–94% in plan-once. The excluded remainder is recorded as
  `env_and_other_s`
- **caveat**: `time.perf_counter()` does not synchronise the GPU, so CUDA work
  launched inside `agent.act` can land outside the timed region. A synchronised
  wall clock agreed with these figures to within 1.5 percentage points

## Reference values, and what they are not

- the ± figures come from an **unpaired** two-proportion formula (1.96 SE at n=150):
  0.061 MPC/CEM, 0.100 MPC/GD, 0.104 and 0.113 plan-once
- the **formula** was fixed before the results; its **values** depend on the observed
  baseline rate, so they were not knowable in advance
- the comparison is structurally **paired** — a seed gives both arms the same
  episodes — but no per-episode outcomes are logged, so the within-pair covariance
  is unknown and these values do not describe this design's sensitivity
- an arithmetic yardstick, not a test and not a claim of equivalence. Nothing here
  shows the three negative deltas are zero

## Setup

| Setting | Value |
|---|---|
| Env / data | PushT, dataset goals |
| Episodes, seeds | 50 per seed; seeds 100, 101, 102 (150 pooled per cell) |
| Goal horizon | 25 |
| MPC | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| Plan-once | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Commits compared | `da38cc7` (`main`) against `dd029b8` — *Planner acceleration PR1/4: bf16 autocast, isolated*. Later commits on this branch are documentation only |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| TF32 matmul | Off, so the baseline is true full precision |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run

Run every cell at seeds 100, 101 and 102, from this checkout and from `main`, then
pool. Add `planner.precision=bf16` for the reduced-precision arm, leave it off for
the baseline. One seed reproduces one column only.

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
- **plan-once**: `--config-name=plan_cem`, and `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **GD**: `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
  planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
  +planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
  `--config-name=plan_gd` for plan-once
