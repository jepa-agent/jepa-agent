# Reduced-precision planning

**Change.** Planning rollouts can opt in to a reduced-precision number format for
the world model's arithmetic. It is off by default; nothing changes unless it is
switched on. Training is untouched.

**Why.** Planning re-runs the world model many times per decision. Narrower
numbers do not reduce the operation count, but they can raise arithmetic
throughput on hardware with reduced-precision units; here that shows up as
roughly half the measured planning time.

**Measured in isolation.** Earlier figures on this branch came from a stack of
four changes applied together, and a combined speed-up cannot be split back into
per-change claims. This branch was rebuilt so it carries this one change and
nothing else, against unmodified `main`. The old stacked numbers do not carry
over and should not be compared with these.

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

| Setting | Success: off → on | Per seed (off / on) | s / episode-replan | Peak memory | Why it matters |
|---|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.913 (−0.007) | 0.92/0.96/0.88 → 0.92/0.96/0.86 | 23.29 → 10.77 (**−53.8%**) | 13.2 → 13.7 GB (**+4.0%**) | The protocol the group settled on. Largest absolute saving of any cell: 12.5 s off each episode-replan. |
| MPC, GD | 0.733 → 0.700 (−0.033) | 0.78/0.70/0.72 → 0.70/0.68/0.72 | 2.88 → 1.30 (**−54.8%**) | 44.1 → 48.4 GB (**+9.8%**) | The largest drop of the four; its absolute value is still under this cell's 1.96 SE reference value of 0.100. |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → 0.66/0.68/0.76 | 23.30 → 10.79 (**−53.7%**) | 13.2 → 13.7 GB (+4.0%) | Same pooled rate from different per-seed values. |
| Plan-once, GD | 0.533 → 0.513 (−0.020) | 0.58/0.48/0.54 → 0.50/0.52/0.52 | 2.85 → 1.28 (**−55.0%**) | 44.1 → 48.4 GB (+9.8%) | — |

Every absolute delta falls under its cell's 1.96 SE reference value of 0.061,
0.100, 0.104 and 0.113. **Every absolute delta is below its unpaired 1.96 SE reference value.**

The single-seed screen looked worse. At seed 100 alone the deltas were 0.00
(MPC/CEM), −0.08 (MPC/GD), −0.02 (plan-once/CEM) and −0.08 (plan-once/GD) — three
of the four negative. Pooled over three seeds they are −0.007, −0.033, +0.000 and
−0.020, every absolute value below its cell's reference value.

Stated carefully, because the tempting reading is stronger than the arithmetic:
three of the four pooled deltas are still **negative**, and what changed is only
that their absolute values now fall below the unpaired reference values. Nothing
here shows they are zero. The per-seed column above gives the seed-100 values
themselves; what does not follow is any conclusion about why they moved. For scale, the baseline's own spread across these seeds is 0.88 to 0.96 on
MPC with CEM.

**Peak memory goes up, not down.** Expected rather than a fault: the
full-precision values are kept and the reduced-precision copies are created
alongside them, so both are resident and the copies count towards the peak.
Anyone switching this on for a memory saving will not get one on this workload.

## What the numbers do and do not support

| Supported | Not supported |
|---|---|
| A large speed-up, roughly halving planning time in every cell tested | That planning quality is **unaffected**. Every absolute delta is below its 1.96 SE reference value, which is a weaker statement: every absolute delta falls under its 1.96 SE reference value, which says nothing about a real regression of a few points either way |
| Every absolute delta below its 1.96 SE reference value, in all four cells | A memory saving. There is none here; peak memory **rises** by 4.0% to 9.8% |
| Off by default, so no existing behaviour changes | Anything about training, which is untouched |

One further caveat, recorded on the fused-attention branch and repeated here
because it bears on this change. That branch records a **tensor-level**
measurement for the kernel swap: a measured maximum absolute difference of
1.2e-07 between the fused and manual attention outputs, with **both** paths at
full precision. It is a maximum over the tensors its parity test exercises, not
a guaranteed bound. Under reduced precision that same tensor-level comparison is about
3.4e-03, roughly 28,000 times larger.

To be clear about what is being compared, since the same page also carries much
smaller planning-level numbers: 1.2e-07 and 3.4e-03 are differences between
attention outputs, while 1.5e-08 and 1.7e-09 are relative differences in mean
final `state_dist` over 50 episodes. They are different quantities and the ratio
above relates only to the first pair. The point stands either way — a figure
measured at full precision must not be read as covering reduced precision.

## Reference: exact settings

Everything below was fixed across both arms; only the branch and the precision
setting differed.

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
| Accelerated full-precision matrix mode | Off, so the comparison is against true full precision |
| Reporting | Off — plotting, decoding and latent saving disabled |

## How to re-run

Run every cell **for each of seeds 100, 101 and 102**, from this checkout and
from `main`, then pool; a single seed reproduces one column only. Add
`planner.precision=bf16` for the reduced-precision arm and leave it off for the
baseline. Closed loop, one seed shown:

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

## Status

**Three seeds, complete.** Seeds 100, 101 and 102, 50 episodes per seed per
setting, one A100 80 GB.

Every absolute delta is below its unpaired 1.96 SE reference value. The deltas are −0.007, −0.033, +0.000 and
−0.020, against 1.96 SE reference values of 0.061 to 0.113. That is the statement the data
supports; it is not equivalence, and the largest drop sits at a third of its
cell's reference value rather than comfortably inside it.

Worth keeping visible: at seed 100 the deltas were 0.00, −0.08, −0.02 and −0.08,
and that version of this page recorded that three of four moving the same way was
"not something to wave through". With three seeds every absolute value falls
below its reference value. They do not become zero, and three of the four remain
negative.
