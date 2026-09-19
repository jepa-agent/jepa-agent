# Fused attention

**Change.** The world-model predictor's attention is computed by one fused
PyTorch kernel instead of the four hand-written steps it replaces (score, mask,
normalise, weight). Nothing about the planning protocol changes: same
checkpoint, same episodes, same number of replans, same actions taken per
replan. The only difference is how the same mathematics is executed on the GPU.

**Why.** Planning re-runs the world model many times per decision, so attention
dominates the cost of a plan. The hand-written version materialises the full
score matrix for every candidate in memory; the fused kernel never does.

## Results

One seed. Every number below is a single observation, **not an average over
seeds**. Identical code has moved success rate by as much as 0.12 between seeds
of this benchmark, so no success difference here is large enough to be real.

`MPC` is 20 replans x 5 env steps (`plan_mpc`); `plan-once` is 1 replan x 25 env
steps. Full settings in the reference table below.

| Setting | Success, before → after | s / episode-replan | Peak memory | Why it matters |
|---|---|---|---|---|
| MPC, CEM | 0.92 → 0.92 | 23.3 s → 15.9 s (**32% less**) | 13.2 GB → 4.0 GB (**69% less**) | The protocol the group settled on. Same result, a third less time, a third of the memory. |
| Plan-once, CEM | 0.68 → 0.68 | 23.3 s → 15.9 s (**32% less**) | 13.2 GB → 4.0 GB (**69% less**) | Same saving without re-planning, so the gain is not an artefact of the loop. |
| MPC, GD | 0.78 → 0.80 | 2.88 s → 1.91 s (**34% less**) | 44.1 GB → 20.9 GB (**53% less**) | Largest absolute memory saving. The success change is within noise. |
| Plan-once, GD | 0.58 → 0.58 | 2.84 s → 1.87 s (**34% less**) | 44.1 GB → 20.9 GB (**53% less**) | Consistent with the other three: the saving does not depend on planner or loop. |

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

## Does it change planner outputs?

A fused kernel adds up the same numbers in a different order, so small
differences are expected. How small depends entirely on the planner. Figures are
the relative difference in mean final `state_dist` over the 50 episodes, this
branch against `main`.

| Planner | How it uses the world model | Plan-once | MPC |
|---|---|---|---|
| CEM | Forward only | 1.5e-08 | 1.7e-09 |
| GD | Differentiates through it | **5.3e-03** | **2.9e-02** |

With CEM the mean final distance is **identical to six decimal places** across
old and new code (37.905530 plan-once, 87.306023 MPC). With GD it differs in the
first decimal, and the gap grows roughly five-fold when twenty times more
planning is done.

**The likely reason**, stated as a hypothesis rather than a measurement: CEM only ever runs the model forward, and a difference this small does
not change which candidate scores best. GD differentiates
through the model a hundred times per plan, so the difference enters every one of
those steps and compounds. Whether the true cause is the fused kernel's
derivative differing from the hand-written one, or ordinary amplification of a
tiny forward difference by an iterative optimiser, is **not yet tested**. A
single run with the optimiser limited to one step would separate the two.

**What the numbers show:** results match the old code for CEM and
do not match it exactly for GD. GD success did
not get worse (0.58 against 0.58, and 0.80 against 0.78), so this is about exact
agreement, not about planning quality.

## Reference: exact settings

Everything below was fixed across both arms; only the branch differed.

| Setting | Value |
|---|---|
| Environment / data | PushT, dataset goals |
| Episodes, seed | 50, seed 100 |
| Goal horizon | 25 |
| MPC (closed loop) | `plan_mpc`, 20 replans x 5 env steps, `objective=staged` |
| Plan-once (open loop) | `plan_cem` / `plan_gd`, 1 replan x 25 env steps, `objective=last` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Hardware | One A100 80 GB |
| Reporting | Off — plotting, decoding and latent saving disabled, or the run measures video generation instead of planning |

## How to re-run

From this checkout and from `main`, one run each, then compare. Closed loop:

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

For GD, swap the planner block for
`planner=gd planner.horizon_env_steps=25 planner.lr=0.1 planner.opt_steps=100
planner.sample_type=zero planner.action_noise=0 +planner.optimizer=adam
+planner.use_cosine_scheduler=true`, and use `--config-name=plan_gd` for open loop.

`s / episode-replan` is `t_act_s` summed over replans divided by `n_active` summed
over the same replans, both already recorded per replan in `per_iter_logs.json`.
Dividing by `n_active` keeps retired episodes from flattering the number.

## Status

**Initial results.** Every number on this page is random seed 100, 50 episodes
per setting, one A100 80 GB.

A single seed is a first look, not a settled number: identical code has moved
success rate by as much as 0.12 between seeds of this benchmark, which is wider
than every success difference in the table above. Runs at two further seeds are
under way for all four settings and will be added here before this is proposed
for merge.

Where the extra seeds actually matter, since it is not uniform: with CEM this
change's outputs matched `main` to six decimal places, so its success rate has
little room to move. With GD the outputs differ (5.3e-03 and 2.9e-02), so GD
success **can** move, and the 0.80 against 0.78 above is a single observation.
