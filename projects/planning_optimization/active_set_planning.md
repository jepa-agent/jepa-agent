# Active-set planning

**Change.** The agent loop plans only for the episodes that are still running.
`run_episode` hands `agent.act` the episode's live rows (`episode.active`, an
`EpisodeView` with the episode's read surface restricted to `episode_idx =
where(~done)`), and `episode.step(actions, episode_idx)` scatters those episodes'
actions into the lockstep block with the env no-op everywhere else. A
finished episode is never planned for, so per-replan planning cost tracks the
number of unfinished episodes instead of `max_replans × B`. Design:
`docs/design/agents.md`.

Before this, the loop planned all `B` rows every replan and masked finished
rows to the no-op afterwards — under MPC with 50 episodes and 20 replans, most
of the GD budget went to episodes that had already succeeded.

## What moved

- `BatchEpisode.active` / `EpisodeView` — the live rows, same attributes as
  the episode (`last_obs`, `observed`, `executed`, `num_fs_actions`, `action_spec`)
  plus `episode_idx` and `batch_size`.
- `BatchEpisode.step(actions, episode_idx=None)` — scatter, convert, step the env
  (all rows, lockstep), record; returns the live episodes' `Feedback` (with
  `feedback.episode_idx`). `ActionSpaceSpec.mask_done` is retired: the scatter is
  the mask.
- `PlannerAgent` keeps its warm-start memo for the full batch and indexes it
  by the episodes in view; the goal it plans toward is `Goal.select(episode_idx)`
  (`ObsGoal` indexes its obs, batch-free goals return themselves).
- Adaptation sees live-row transitions only — it no longer trains on parked
  rows' no-op steps (the batch-1 paper protocol is unaffected).
- Each replan's log entry records `t_act_s` and `n_active`.

## Benchmark

Full MPC evaluation on wall (`tworoom`) with the temporal-straightening
DINOv2(patch)+proj world models: `plan_mpc` (20 replans × 5 env steps, GD
100 steps, Adam + cosine), 50 episodes, dataset goals, seeds 100 and 101,
one H200. Two checkpoints: the baseline (no straightening, ~90% MPC success —
a handful of episodes never finish) and the straightened arm (λ = 1e-1, 100%
success — every episode finishes within 3–4 replans). `t_act_s` is the time
inside `agent.act`, summed over replans.

![time per replan](assets/active_set_planning_time_per_replan.png)

| | baseline (λ = 0) | straightened (λ = 1e-1) |
|---|---|---|
| act time, full-batch → active-set | 683 s → 163 s (×4.2) | 120 s → 68 s (×1.8) |
| rows planned | 1000 → 195 | 175 → 90 |
| replans run | 20 → 20 | 3–4 → 3–4 |
| success (seed 100 / 101) | 0.88/0.94 → 0.88/0.92 | 1.00/1.00 → 1.00/1.00 |
| job wall time | 13.1–13.5 min → 4.2–4.5 min | 2.3–3.2 min → 1.9–2.0 min |

- The full-batch loop costs a flat ~34 s per replan regardless of how many
  episodes are live; the active-set loop tracks the live count — 36 s at
  replan 1 (all 50 rows), then ~5.5 s once ~6 rows remain.
- The saving is sublinear in rows at the tail (6/50 rows is an 8.3× FLOP cut
  but a ~6× time cut): the 100 sequential GD steps have a per-step latency
  floor. It is never slower than the full batch.
- Where every episode finishes fast (the straightened arm), the loop's
  early termination already does most of the work; active-set planning
  shaves the transition replans.
- Success rates are unchanged up to GPU float noise: a row planned inside a
  50-row batch and inside a 6-row batch can differ at the last bit (kernel
  selection by shape), and 100 GD steps can amplify that into a different,
  equally valid plan — one episode on seed 101 flipped. Per-sample
  protocols (B = 1) are bit-identical.

## Reproducing

Run the same `plan_mpc` evaluation from two checkouts — the commit before
the change (`b602437`, which already logs `t_act_s`) and after — into
sibling run directories, then plot:

```bash
# one run per (checkout, checkpoint, seed); hydra.run.dir names the arm
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
    env=tworoom dataset=tworoom seed=100 \
    ckpt_path=<wall_proj_base>/checkpoints/model_latest.pt \
    hydra.run.dir=<bench>/old_s100          # and new_s100, old_str_s100, ...
uv run --with matplotlib python projects/planning_optimization/plot_time_per_replan.py <bench>
```
