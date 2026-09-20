# Fused attention

**Change.** The world-model predictor's attention is computed by one fused
PyTorch kernel instead of the four hand-written steps it replaces (score, mask,
normalise, weight). Nothing about the planning protocol changes: same
checkpoint, same episodes, same replan budget (`max_replans=20`) and the same
number of environment steps per replan. The replans actually executed can differ,
since episodes retire when they succeed. The only difference is how the same mathematics is executed on the GPU.

**Why.** Planning re-runs the world model many times per decision, so attention
is a substantial part of the cost of a plan — replacing it alone cuts about a
third off, which shows it is substantial without establishing that it dominates. The hand-written version materialises the full
score matrix for every candidate in memory; the fused kernel never does.

## Results

`MPC` allows up to 20 replans with 5 environment steps per executed replan
(`plan_mpc`); episodes retire when they succeed, so fewer may run. `plan-once` is
a single replan with 25 environment steps. Full settings in the reference table below.

Success is pooled over the three seeds (150 episodes per cell); the per-seed
values are given so no mean hides a spread. The **formula** was fixed before any of these numbers existed — 1.96 standard errors of a difference of two
proportions at n=150 — but the values depend on the observed baseline rate, so
they are not confidence bounds on each delta.

These are **reference values from an unpaired formula**, not a measure of this
design's sensitivity. The formula — 1.96 and 2.8 standard errors of a difference
of two proportions at n=150 — was fixed before the results; the numbers it
produces depend on the observed baseline rate, so the values themselves were not
knowable in advance and are not predeclared bars.

They are a yardstick only. The comparison is structurally **paired** — a given
seed hands both arms the same episode initialisations — and these runs log no
per-episode outcomes, so the within-pair covariance is unknown. That covariance
is what would set the real sensitivity, and it could make the comparison sharper
than these numbers suggest or weaker. Recording per-episode outcomes is follow-up
work.

| Cell | 1.96 SE | 2.8 SE |
|---|---|---|
| MPC, CEM | 0.061 | 0.088 |
| MPC, GD | 0.100 | 0.143 |
| Plan-once, CEM | 0.104 | 0.148 |
| Plan-once, GD | 0.113 | 0.161 |

**What is reported below is only this: whether each delta's absolute value falls
below its cell's 1.96 SE reference value. That is an arithmetic comparison, not
an inference — not a test, not a statement about this design's sensitivity, and
not a claim of equivalence.**

| Setting | Success: main → this | Per seed (main / this) | s / episode-replan | Peak memory | Why it matters |
|---|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88 → same | 23.29 → 15.90 (**−31.7%**) | 13.2 → 4.0 GB (**−69.3%**) | The protocol the group settled on. Same success, a third less time, under a third of the memory. |
| MPC, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → 0.80/0.68/0.72 | 2.88 → 1.91 (**−33.6%**) | 44.1 → 20.9 GB (**−52.6%**) | Largest absolute memory saving. Pools to the same rate from different per-seed values. |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → same | 23.30 → 15.94 (**−31.6%**) | 13.2 → 4.0 GB (**−69.4%**) | Same saving without re-planning, so it is not an artefact of the loop. |
| Plan-once, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54 → same | 2.85 → 1.88 (**−33.9%**) | 44.1 → 20.9 GB (**−52.6%**) | Consistent with the other three. |

The 1.96 SE reference values are 0.061 (MPC/CEM), 0.100 (MPC/GD), 0.104 and 0.113 (plan-once).
Every delta is 0.000. Three of the four cells match seed for seed; MPC with GD
reaches the same pooled rate from different per-seed values, which is the only cell whose
per-seed success rates differ from the baseline's.

The memory saving is the part worth having. On the 80 GB card used here both
arms fit comfortably, so nothing was failing before; what changes is headroom.
GD's peak drops from 44.1 GB to 20.9 GB, freeing roughly 23 GB, and CEM's from
13.2 GB to 4.0 GB. That headroom is what allows more candidates per plan, or the
same run on a smaller card.

## Which kernel actually ran

Reviewers asked which of PyTorch's attention implementations gets selected. This
was **measured, not inferred** — the installed version offers no way to ask which
one it would choose, so an earlier guessed answer was thrown away. A real
predictor-sized attention call is run under a profiler and identified from the
GPU operation that actually executes; the check refuses to report at all if it
matches none or more than one.

**Result: the memory-efficient implementation**, under both full and reduced
precision.

## Agreement at the kernel, measured separately

Distinct from the planning figures below, and easy to confuse with them. Comparing
the fused kernel's output tensor against the manual computation directly, in eval
mode, gives a **measured maximum absolute difference of 1.2e-07** with both paths
at full precision. It is a measured maximum over the tensors exercised by
`test_fused_attention_matches_the_manual_computation`, not a guaranteed bound.

Under reduced precision the same tensor-level comparison is about **3.4e-03**,
roughly 28,000 times larger — so the full-precision figure must not be read as
covering bf16. Both numbers are recorded in `CHANGELOG.md` and in that test's
docstring.

## Does it change planner outputs?

A fused kernel adds up the same numbers in a different order, so small
differences are expected. How small depends entirely on the planner. Figures are
the relative difference in mean final `state_dist` over the 50 episodes, this
branch against `main`.

| Planner | How it uses the world model | Plan-once | MPC |
|---|---|---|---|
| CEM | Forward only | 1.5e-08 | 1.7e-09 |
| GD | Differentiates through it | **5.3e-03** | **2.9e-02** |

With CEM the mean final distance **agrees to six decimal places** across
old and new code (37.905530 plan-once, 87.306023 MPC). With GD it differs in the
first decimal, and the gap grows roughly five-fold under MPC, which
allows up to twenty replans rather than one.

**The likely reason**, stated as a hypothesis rather than a measurement: CEM only ever runs the model forward, and a difference this small does
not change which candidate scores best. GD differentiates
through the model a hundred times per plan, so the difference enters every one of
those steps and compounds. Whether the true cause is the fused kernel's
derivative differing from the hand-written one, or ordinary amplification of a
tiny forward difference by an iterative optimiser, is **not yet tested**. A
single run with the optimiser limited to one step would separate the two.

**What the numbers show:** results match the old code for CEM and
do not match it exactly for GD. **Pooled** GD success did not worsen — 0.733
against 0.733 under MPC, 0.533 against 0.533 plan-once — but per seed it moves in
both directions under MPC (0.78/0.70/0.72 becomes 0.80/0.68/0.72), so this is a
statement about the pooled figures and about exact agreement, not a claim that no
seed changed.

## Reference: exact settings

Everything below was fixed across both arms; only the branch differed.

| Setting | Value |
|---|---|
| Environment / data | PushT, dataset goals |
| Episodes, seeds | 50 episodes per seed; seeds 100, 101 and 102 (150 per cell pooled) |
| Goal horizon | 25 |
| MPC (closed loop) | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| Plan-once (open loop) | `plan_cem` / `plan_gd`, 1 replan, 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM's released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Reporting | Off — plotting, decoding and latent saving disabled, or the run measures video generation instead of planning |

## How to re-run

Run every cell **for each of seeds 100, 101 and 102**, from this checkout and
from `main`, then pool. A single seed reproduces only one column of the tables
above, not the pooled figures. Closed loop, one seed shown:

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

Repeat the whole command with `seed=101` and `seed=102` for the other two
columns.

The three `~planner.*` deletions are **required** and are easy to miss. `plan_mpc`
carries a GD-shaped planner block inline, so `action_noise`, `sample_type` and
`lr` survive the `planner=cem` group swap and reach `CEMPlanner.__init__`, which
rejects them. Without the deletions the run dies at construction. This is the
command that produced the numbers above; an earlier version of this page omitted
the deletions and did not run.

Open loop: use `--config-name=plan_cem`, and replace the loop settings with
`max_replans=1 agent.n_taken_env_steps=25 objective=last`.

For GD, swap the planner block for
`planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`, and use `--config-name=plan_gd` for open loop.

`s / episode-replan` is `t_act_s` summed over replans divided by `n_active` summed
over the same replans, both already recorded per replan in `per_iter_logs.json`.
Dividing by `n_active` keeps retired episodes from flattering the number.

## Status

**Three seeds, complete.** Seeds 100, 101 and 102, 50 episodes per seed per
setting, one A100 80 GB.

All four deltas are 0.000, so each is below its unpaired 1.96 SE reference value. That
is not a claim of equivalence — the unpaired reference values put the deltas well inside 1.96 SE; what the paired
structure would actually support is unknown without per-episode outcomes.

Kept separate from the success result, because they are different questions. For
CEM the mean final `state_dist` **agrees with `main` to six decimal places**; the
relative difference is small but **nonzero** (1.5e-08 and 1.7e-09), so the
outputs are close, not identical. For GD it differs in the first decimal, as the
section above sets out, MPC with GD is the only cell whose per-seed
success rates differ from the baseline's while pooling to the same rate;
plan-once with GD matches seed for seed.
