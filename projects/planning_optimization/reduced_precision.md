# Reduced-precision planning

**Change**: planning rollouts can opt in to bf16 autocast for the world model's
arithmetic. Off by default; training untouched.

**Result**: roughly half the planning time, but **not a free win** — it costs
elsewhere. Read the caveats before switching it on.

> **Measured in isolation.** This branch now carries only this change, measured against
> unmodified `main`. Any earlier figures on it combined several changes at once and do not
> carry over.

## Caveats — why this is not a free win

- **success moves down in three of four cells**: pooled deltas −0.007, −0.033,
  +0.000, −0.020. Every absolute value is under its cell's reference value, but
  **three of four are negative and none is positive.** This is the only one of the
  four changes with that pattern
- **the single-seed screen was worse still**: at seed 100 the deltas were 0.00,
  −0.08, −0.02, −0.08. Three seeds shrink the pattern — open loop/CEM reaches
  exactly +0.000 — but closed loop + CEM, closed loop + GD and open loop/GD stay negative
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
| **You gain** | 54–55% less planning time in every cell; 12.5 s off each episode-replan in closed loop + CEM |
| **You pay** | success down in 3 of 4 cells (up to −0.033); peak memory **up** 4–10%; tensor-level numerical agreement ~28,000x looser |
| **Setup cost** | none — one config flag, no build step, no first-call penalty |

- **it does not trade quality uniformly**: mean final `state_dist` actually
  *improves* in closed loop + CEM (78.68 → 75.54) while success dips 0.007, and worsens for
  GD (50.86 → 52.86). Success rate and distance disagree here, so "bf16 hurts
  quality" is too simple a summary
- **GD is the worse case on every quality signal**: largest success drop
  (−0.033), worse distance, and a worse final planning loss (1.218 → 1.372)

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `closed loop` allows up to 20
replans with 5 env steps per executed replan; `open loop` is 1 replan, 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| closed loop, CEM | 0.920 → 0.913 (−0.007) | 0.92/0.96/0.88 → 0.92/0.96/0.86 | 23.29 → 10.77 (**−53.8%**) | 13.2 → 13.7 GB (**+4.0%**) |
| closed loop, GD | 0.733 → 0.700 (**−0.033**) | 0.78/0.70/0.72 → 0.70/0.68/0.72 | 2.88 → 1.30 (**−54.8%**) | 44.1 → 48.4 GB (**+9.8%**) |
| open loop, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → 0.66/0.68/0.76 | 23.30 → 10.79 (**−53.7%**) | 13.2 → 13.7 GB (+4.0%) |
| open loop, GD | 0.533 → 0.513 (−0.020) | 0.58/0.48/0.54 → 0.50/0.52/0.52 | 2.85 → 1.28 (**−55.0%**) | 44.1 → 48.4 GB (+9.8%) |

- **largest absolute saving of any cell**: 12.5 s off each episode-replan in
  closed loop + CEM (23.29 → 10.77)
- **mechanism**: narrower numbers do not reduce the operation count; they can raise
  throughput on hardware with reduced-precision units, which here shows up as
  roughly half the measured time
- **for scale**: the baseline's own spread across these seeds is 0.88–0.96 on
  closed loop + CEM, wider than any delta in the table

### Checked against the same branch with the flag off

The `off` column above comes from `main`. Running this branch at `planner.precision=fp32`
instead gives the same numbers, so the deltas are the flag's and not the branch's:

| | CEM | GD |
|---|---|---|
| success | 0.920 vs 0.920 | 0.733 vs 0.733 |
| s / episode-replan | 23.29 vs 23.30 | 2.88 vs 2.88 |
| peak memory | 13.2 vs 13.2 GB | 44.1 vs 44.1 GB |

Closed loop only; the two open loop rows still compare against `main`.

![reduced precision, patch encoder](assets/patch_bf16.png)

*The table above, plotted: seconds per episode-replan on a log scale, peak memory, and
mean success rate with the three individual seeds as dots. Patch encoder, `main` against
reduced precision. The success panel is descriptive; three seeds do not
support reading a few points as a result.*

## The same change on the pooled encoder

This section uses a second model, which encodes each frame as 1 token instead of 196.
Protocol, floor, caveats, the commit, and the definition of "baseline" in this section --
which is the unchanged pooled arm, not `main` -- and how to re-run:
[measurement_protocol.md](measurement_protocol.md). This row compares the baseline against
reduced precision, both at the same commit, with `planner.precision=bf16`. Each cell is
3 seeds on an A100, and the timings include the first, cold call.

![reduced precision against baseline](assets/pooled_bf16.png)

*The table above, plotted: seconds per episode planned on a log scale, peak memory,
and mean success rate, baseline against reduced precision, for all four cells. Dots on the
success panel are the three individual seeds: that panel is descriptive, and the
design does not support reading a few points of difference as a result. 3 seeds, A100.*

| cell | s/episode off → on | speed | peak GB off → on | success off → on | goal dist |
| --- | --- | --- | --- | --- | --- |
| closed loop, CEM | 1.3063 → **0.3474** | **3.76x** | 1.070 → 0.828 | 0.520 → 0.587 | −3.6 |
| open loop, CEM | 1.3387 → **0.3734** | **3.58x** | 1.070 → 0.828 | 0.193 → 0.167 | −0.9 |
| closed loop, GD | 0.1664 → 0.1820 | **0.91x** | 0.509 → **0.570** | 0.567 → 0.540 | **+19.4** |
| open loop, GD | 0.1282 → 0.1500 | 0.85x, marginal | 0.509 → **0.570** | 0.207 → 0.187 | +2.4 |

- **the split by planner is the result**: sampling gains 3–4x; gradient is slower and its memory rises, the same direction the patch measurements saw and left untraced
- **on these four cells** the guidance points the other way from the patch section above
- **largest quality movement in the pooled grid**: goal distance +19.4 on closed loop + GD, and success negative on 3 of 4 cells
- **objective**, instrumented pass, 1 seed, no control: the only one of the four differing from baseline on every cell. It is also the only one changing numeric precision by construction; the observation is consistent with that and one seed cannot tie them
- **placement caveat**: open loop + CEM met the 64-CPU host on 3 of 3 runs against the baseline's 0, if host placement affects timing, that imbalance may confound this cell; direction and size were not established. open loop gradient carries the reverse asymmetry, 2 against 1, so its magnitude should not be quoted; how much of the 15% it accounts for was not measured

### Corroboration from the instrumented pass

A separate untimed run on an instrumented branch measured the per-round cost. It is
single-seed and uncontrolled, so it corroborates the table above and cannot revise it.
These values are descriptive: do not use them to compare changes or to revise the
controlled timing result.

| cell | timed grid, 3 seeds | instrumented pass, 1 seed |
| --- | --- | --- |
| closed loop, CEM | 3.76x | 3.97x |
| closed loop, GD | 0.91x | 0.78x |
| open loop, CEM | 3.58x | 3.63x |
| open loop, GD | 0.85x | 0.94x |

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| closed loop, CEM | 78.68 → **75.54** | 44.99 → 21.02 | 0.084 → 0.074 | 13.79 → 14.04 GB |
| closed loop, GD | 50.86 → 52.86 | 0.707 → 0.336 | 1.218 → **1.372** | 46.57 → 50.62 GB |
| open loop, CEM | 42.71 → 42.69 | 116.5 → 54.0 | 0.170 → 0.171 | 13.79 → 14.04 GB |
| open loop, GD | 47.10 → 50.02 | 1.423 → 0.640 | 13.053 → 13.935 | 46.57 → 50.62 GB |

- **the picture is planner-dependent, not uniformly negative**: closed loop + CEM improves
  on both distance (78.68 → 75.54) and final loss (0.084 → 0.074), while
  open loop/CEM splits — distance slightly better (42.71 → 42.69), final loss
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
| closed loop, CEM | 23.298/23.268/23.299 | 10.766/10.774/10.764 | 0.1% / 0.0% | −53.8% |
| closed loop, GD | 2.882/2.874/2.870 | 1.296/1.298/1.301 | 0.2% / 0.2% | −54.8% |
| open loop, CEM | 23.313/23.295/23.292 | 10.794/10.787/10.796 | 0.0% / 0.0% | −53.7% |
| open loop, GD | 2.835/2.853/2.849 | 1.275/1.294/1.269 | 0.3% / 1.0% | −55.0% |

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
  efficiency and fixed-overhead amortisation. Batch size can even change
  kernel output. Exact speed attribution would
  need matching `n_active` trajectories, or timings conditioned on batch size
- **it covers almost the whole run anyway**: planning is 98–99.8% of wall time in
  every closed loop cell and 85–94% in open loop. The excluded remainder is recorded as
  `env_and_other_s`
- **caveat**: `time.perf_counter()` does not synchronise the GPU, so CUDA work
  launched inside `agent.act` can land outside the timed region. A synchronised
  wall clock agreed with these figures to within 1.5 percentage points

## On the success differences

Reported as measured, not as established costs. At 150 episodes per cell a few-episode difference
cannot be separated from run-to-run variation, and the per-episode outcomes a paired comparison
would need are not logged. The direction is what reduced precision would be expected to produce —
see `full_cast_precision.md` for why the gradient planner pays and the search planner does not.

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
| Commits compared | [`da38cc7`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/da38cc7a7ab0f9b71134346564edbb73d8fe2f3a) (`main`; every bare `main` in this document is that commit) against [`dd029b8`](https://github.com/agentic-learning-ai-lab/jepa-agent/tree/dd029b8015868fa3451581310efbda1a34d33d7c) — *Planner acceleration PR1/4: bf16 autocast, isolated*. The branch has moved since: the `bf16-full` mode was added after, touching the two planners and their configs, so these rows describe the branch at `dd029b8` and not its head |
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
- **open loop**: `--config-name=plan_cem`, and `max_replans=1
  agent.n_taken_env_steps=25 objective=last`
- **GD**: `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
  planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
  +planner.optimizer=adam +planner.use_cosine_scheduler=true`, with
  `--config-name=plan_gd` for open loop
