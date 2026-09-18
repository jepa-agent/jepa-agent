# Encode the starting observation once per plan

**Change.** Each replan encodes the episode's starting observation one
time and reuses that result for every candidate it scores, instead of copying the
raw pixels once per candidate and encoding all of those copies. The candidates
were always identical at that point, so the old code encoded the same picture two
hundred times over. Nothing about the planning protocol changes.

**Why.** The starting observation is fixed for the whole plan — only the actions
being considered differ. Encoding it per candidate is repeated work that grows
with the number of candidates.

## Results

One seed. Every number is a single observation, **not an average over seeds**.

`MPC` is 20 replans x 5 env steps (`plan_mpc`); `plan-once` is 1 replan x 25 env
steps. Full settings in the reference table below.

| Setting | Success, before → after | s / episode-replan | Peak memory | Why it matters |
|---|---|---|---|---|
| MPC, CEM | 0.92 → 0.92 | 23.3 s → 22.1 s (**5.1% less**) | +16 MB | The protocol the group settled on. Small but free. |
| Plan-once, CEM | 0.68 → 0.68 | 23.3 s → 22.1 s (**5.1% less**) | +16 MB | Same saving without re-planning. |
| MPC, GD | 0.78 → 0.78 | 2.88 s → 2.82 s (2.2% less) | +16 MB | Smaller share, because a GD replan is far cheaper to begin with. |
| Plan-once, GD | 0.58 → 0.58 | 2.84 s → 2.79 s (1.7% less) | +16 MB | **The smallest saving of the four**, for the reason given below. |

Success rate and the full per-replan `n_active` sequence are unchanged in all
four settings.
The extra 16 MB is the cached encoding being held for the length of a plan.

The saving is larger for CEM because it scores 200 candidates per replan, so the
repeated encoding it removes is a bigger share of the work. GD's replan is
roughly eight times cheaper overall, so under plan-once the saving comes to under
two percent.

## Does it change planner outputs?

This change reorders when work happens rather than what is computed, so its
numbers might be expected to come out exactly the same. They do under plan-once.
Under MPC they do not: mean final `state_dist` 86.3157 against 87.3060, a
relative difference of 1.1e-02.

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

**What the numbers show:** the success rate and the full per-replan `n_active` sequence
are preserved, and the output is **not** an exact digit-for-digit match, because the
encoder's output depends slightly on how many images are encoded together. The
differences seen were confined to the final positions of episodes that had
already failed.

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

## Status

**Initial results.** One random seed (100), 50 episodes per setting, one
A100 80 GB. A single seed is a first look, not a settled number: identical code
has moved success rate by as much as 0.12 between seeds of this benchmark. Runs
at further seeds are prepared and will be added here.
