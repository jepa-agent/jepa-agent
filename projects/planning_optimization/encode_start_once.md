# Encode the starting observation once per plan

**Change.** Each replan encodes the episode's starting observation one
time and reuses that result for every candidate it scores, instead of copying the
raw pixels once per candidate and encoding all of those copies. The candidates were always identical at that
point, so the old code encoded the same picture once per candidate — 200 times
under CEM, and once per parallel action sequence under GD. Nothing about the planning protocol changes.

**Why.** The starting observation is fixed for the whole plan — only the actions
being considered differ. Encoding it per candidate is repeated work that grows
with the number of candidates.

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
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88 → same | 23.29 → 22.10 (**−5.1%**) | +16 MB | The protocol the group settled on. Identical success, seed for seed. |
| MPC, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → same | 2.88 → 2.81 (−2.3%) | +16 MB | Smaller share, because a GD replan is far cheaper to begin with. |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → same | 23.30 → 22.13 (**−5.0%**) | +16 MB | Same saving without re-planning. |
| Plan-once, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54 → same | 2.85 → 2.77 (−2.6%) | +16 MB | The smallest saving of the four, for the reason given below. |

The 1.96 SE reference values for these cells are 0.061 (MPC/CEM), 0.100 (MPC/GD),
0.104 and 0.113 (plan-once). Every delta is **0.000**: this change matched the baseline's success
rate in all four settings at every one of the three seeds, not merely on average. The full
per-replan `n_active` sequence is unchanged too.

The extra 16 MB is the cached encoding held for the length of a plan.

The saving is larger for CEM because it scores 200 candidates per replan, so the
repeated encoding it removes is a bigger share of the work. GD's replan is
roughly eight times cheaper overall, so its saving is 2.3% under MPC and 2.6%
under plan-once, against about 5% for CEM.

## Does it change planner outputs? (measured with CEM)

Everything in this section was measured **with CEM**; the figures below are CEM
figures and the batch sizes quoted are CEM's. The equivalent analysis for GD has
not been done, so nothing here should be read as covering it.

This change reorders when work happens rather than what is computed, so its
numbers might be expected to come out exactly the same. Under CEM they do at
plan-once. Under CEM with MPC they do not: mean final `state_dist` 86.3157
against 87.3060, a relative difference of 1.1e-02.

Traced step by step:

| Step | What was checked | Result |
|---|---|---|
| 1 | Do the two versions encode different numbers of images at once? | Yes — the old code always 200, the new code only the episodes still running. |
| 2 | Does the number still running shrink? | Yes, to 4 for the last ten replans. |
| 3 | Does the encoder give different answers for different batch sizes? | Only at small ones. Sizes 7 to 50 agree exactly with 200; **size 4 does not**. |
| 4 | Is batch size the cause, or just correlated with it? | **Cause.** Padding the batch of 4 back up to 200, encoding, and taking the same rows back gives an exactly identical result. |
| 5 | Which episodes are affected? | Only the 4 that never succeed, during the last ten replans. |
| 6 | Does anything about the outcome change? | No. Success is 0.92 either way and the per-replan `n_active` sequence is identical. |

Ruled out along the way: no normalisation layer that tracks batch statistics is
active, the model is in evaluation mode throughout, and the rollout gives
identical results even when fed a deliberately awkward memory layout.

**What the numbers show, for CEM:** the success rate and the full per-replan
`n_active` sequence are preserved, and the output is **not** an exact
digit-for-digit match under MPC, because the encoder's output depends slightly on
how many images are encoded together. The differences seen were confined to the
final positions of episodes that had already failed. Success and `n_active` are
also unchanged for GD; its numerical agreement was not separately analysed.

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

## Status

**Three seeds, complete.** Seeds 100, 101 and 102, 50 episodes per seed per
setting, one A100 80 GB.

What this supports: the success rate matches the baseline exactly, seed for seed, in every cell. What it does not support: a claim of
equivalence. The unpaired reference values put every delta inside 1.96 SE; what the paired
structure would actually support is unknown without per-episode outcomes.

Separately, and not a success claim: the **CEM** outputs are **not** numerically
exact under MPC, for the batch-shape reason traced above. GD's numerical
agreement was not separately analysed.
