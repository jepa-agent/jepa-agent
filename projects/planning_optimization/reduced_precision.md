# Reduced-precision planning

**Change.** Planning rollouts can opt in to a reduced-precision number format for
the world model's arithmetic. It is off by default; nothing changes unless it is
switched on. Training is untouched.

**Why.** Planning re-runs the world model many times per decision. Halving the
width of the numbers roughly halves the arithmetic.

**Measured in isolation.** Earlier figures on this branch came from a stack of
four changes applied together, and a combined speed-up cannot be split back into
per-change claims. This branch was rebuilt so it carries this one change and
nothing else, against unmodified `main`. The old stacked numbers do not carry
over and should not be compared with these.

## Terms used here

| Term | Plain meaning |
|---|---|
| Search planner | Picks actions by scoring many random candidates and keeping the best. |
| Gradient planner | Picks actions by repeatedly nudging them downhill. |
| Open loop | Plan once, execute the whole plan blind (1 plan, 25 steps). |
| Closed loop | Re-plan after every few steps (20 plans, 5 steps each). |
| Time per planning call | Planning seconds divided by episodes still running. |

## Results

One seed. Every number is a single observation, **not an average over seeds**.

| Setting | Success, off → on | Time per planning call | Peak memory | Why it matters |
|---|---|---|---|---|
| Closed loop, search | 0.92 → 0.92 | 23.3 s → 10.8 s (**54% less**) | 13.2 → 13.7 GB (4% **more**) | The protocol the group settled on. Largest speed-up of any change measured, with success held. |
| Open loop, search | 0.68 → 0.66 | 23.3 s → 10.8 s (**54% less**) | 13.2 → 13.7 GB (4% more) | One episode's difference in 50. |
| Closed loop, gradient | 0.78 → 0.70 | 2.88 s → 1.30 s (**55% less**) | 44.1 → 48.4 GB (10% **more**) | Four episodes' difference in 50. |
| Open loop, gradient | 0.58 → 0.50 | 2.84 s → 1.28 s (**55% less**) | 44.1 → 48.4 GB (10% more) | Four episodes' difference in 50. |

This is the largest speed-up of the four changes measured on this benchmark. Two
things about it need saying plainly.

**Success falls in three of the four settings.** It holds only for the closed-loop
search planner. At one seed over 50 episodes none of these drops can be told apart
from chance — each is within the range identical code produces between seeds, and
every confidence interval spans zero.[^stats] But three moving the same way and
none moving the other is not something to wave through on a tolerance argument
either. Runs at further seeds are what settle it.

**Peak memory goes up, not down.** This surprises people, and it is expected
rather than a fault: the full-precision values are kept and the reduced-precision
copies are created alongside them, so both are resident at once and the copies
count towards the peak. Anyone switching this on for a memory saving will not get
one on this workload. The confirming check — comparing memory actually in use
against memory reserved, with the converted copies tracked separately — costs no
GPU time, because both figures are already recorded by the benchmark.

[^stats]: Differences and 95% confidence intervals, one seed, 50 episodes:
closed-loop search 0.00 [−0.11, +0.11]; open-loop search −0.02 [−0.20, +0.16];
closed-loop gradient −0.08 [−0.25, +0.09]; open-loop gradient −0.08 [−0.27,
+0.12]. Pooling all four, −0.045 [−0.13, +0.04]. Three down and none up gives a
sign test p of 0.125, which is not significant; the four share one seed and one
checkpoint, so they are correlated and cannot stand in for repeated seeds.

## What the numbers do and do not support

| Supported | Not supported |
|---|---|
| A large speed-up, roughly halving planning time in every setting tested | That planning quality is unaffected — one seed settles this neither way |
| Success held exactly in the closed-loop search setting | A memory saving. There is none here; memory rises |
| Off by default, so no existing behaviour changes | Anything about training, which is untouched |

One further caveat, recorded on the fused-attention branch and repeated here
because it bears on this change: the agreement bound quoted for that kernel swap
(about one part in ten million) was measured with **both** paths at full
precision. Under reduced precision the same comparison is about 0.0034 —
some twenty-eight thousand times larger. That bound must not be read as covering
reduced precision.

## Reference: exact settings

Everything below was fixed across both arms; only the branch and the precision
setting differed.

| Setting | Value |
|---|---|
| Environment / data | PushT, dataset goals |
| Episodes, seed | 50, seed 100 |
| Goal horizon | 25 |
| Closed loop | 20 planning calls, 5 environment steps each, staged objective |
| Open loop | 1 planning call, 25 environment steps, final-frame objective |
| Search planner | 200 candidates, top 30 kept, 10 rounds, horizon 25 |
| Gradient planner | 100 steps, step size 0.1, Adam with cosine schedule, horizon 25 |
| Hardware | One A100 80 GB |
| Accelerated full-precision matrix mode | Off, so the comparison is against true full precision |
| Reporting | Off — plotting, decoding and latent saving disabled |

## How to re-run

From this checkout and from `main`, one run each, then compare. Add
`planner.precision=bf16` to the command below for the reduced-precision arm and
leave it off for the baseline. Closed loop:

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<pusht world model> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

Open loop: use `--config-name=plan_cem`, and replace the loop settings with
`max_replans=1 agent.n_taken_env_steps=25 objective=last`.

For the gradient planner, swap the planner block for
`planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`, and use `--config-name=plan_gd` for open loop.

## Status

**Initial results.** One random seed (100), 50 episodes per setting, one
A100 80 GB. A single seed is a first look, not a settled number: identical code
has moved success rate by as much as 0.12 between seeds of this benchmark, which
is larger than every success difference in the table above. That cuts against the
headline speed-up as much as against the success drops. Runs at two further seeds
are prepared and will be added here before any decision is proposed.
