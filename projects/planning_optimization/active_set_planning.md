# Active-set planning

The episode loop plans only for the episodes that are still running, so the
cost of each replan tracks the number of unfinished episodes rather than the
batch size. A full-batch loop plans all `B` rows at every replan, and under MPC
with 50 episodes and 20 replans most of its GD budget goes to episodes that
have already succeeded.

## Usage

Active-set planning is always on and has no flag. The design is in
[Agent design](../../docs/design/agents.md#batched-episodes).

At each replan the loop gives the agent a view of the live episodes only.

```text
# sketch of one replan: run_episode and BatchEpisode.step in jepa_agent/agents/episode.py
view = episode.active                   # rows with done == False
actions = agent.act(view)               # plans len(view.episode_idx) rows, not B
full = fs_noop repeated to (B, n, action_dim)
full[view.episode_idx] = actions        # finished rows keep the no-op
env.step(to_env(full))                  # every row steps, in lockstep
feedback = the live rows' transitions
agent.adapt(feedback)
```

Test-time adaptation learns only from live rows, so it never trains on the
no-op steps. Each replan's log entry records `t_act_s`, the time spent
planning, and `n_active`, the number of live episodes.

## Parity

Success rates are unchanged up to GPU float noise. Kernels are chosen by tensor
shape, so a row planned inside a 50-row batch and inside a 6-row batch can
differ in the last bit. 100 GD steps can amplify that into a different, equally
valid plan, and one episode on seed 101 flipped. Per-sample protocols (B = 1)
are bit-identical.

## Results

This benchmark is not the PushT workload of the
[measurement protocol](measurement_protocol.md). It is a full MPC evaluation on
wall (`tworoom`) with the temporal-straightening DINOv2(patch)+proj world
models, using `plan_mpc` (20 replans × 5 env steps, GD with 100 steps, Adam +
cosine), 50 episodes, dataset goals, seeds 100 and 101, and one H200.

Two checkpoints are compared. The baseline has no straightening and reaches
about 90% MPC success, with a handful of episodes that never finish. The
straightened arm (λ = 1e-1) reaches 100% success, and every episode finishes
within 3–4 replans. Act time is `t_act_s` summed over replans.

![time per replan](assets/active_set_planning_time_per_replan.png)

| | baseline (λ = 0) | straightened (λ = 1e-1) |
|---|---|---|
| act time, full-batch → active-set | 683 s → 163 s (×4.2) | 120 s → 68 s (×1.8) |
| rows planned | 1000 → 195 | 175 → 90 |
| replans run | 20 → 20 | 3–4 → 3–4 |
| success (seed 100 / 101) | 0.88/0.94 → 0.88/0.92 | 1.00/1.00 → 1.00/1.00 |
| job wall time | 13.1–13.5 min → 4.2–4.5 min | 2.3–3.2 min → 1.9–2.0 min |

The full-batch loop costs a flat ~34 s per replan, however many episodes are
live. The active-set loop tracks the live count. It takes 36 s at replan 1 with
all 50 rows, then ~5.5 s once ~6 rows remain.

## Caveats

The saving is sublinear in rows at the tail. Planning 6 of 50 rows cuts FLOPs
by 8.3× but time by only ~6×, because the 100 sequential GD steps have a
latency floor per step. The active-set loop is never slower than the full
batch. When every episode finishes fast, as in the straightened arm, the loop's
early termination already does most of the work, and active-set planning saves
time only on the transition replans.

## Reproduction

Run the same `plan_mpc` evaluation from two checkouts into sibling run
directories, then plot the per-replan times. One checkout is `b602437`, the
commit before the change, which already logs `t_act_s`. The other is any commit
after it.

```bash
# one run per (checkout, checkpoint, seed); hydra.run.dir names the arm
python projects/temporal-straightening/plan.py --config-name=plan_mpc \
    env=tworoom dataset=tworoom seed=100 \
    ckpt_path=<wall_proj_base>/checkpoints/model_latest.pt \
    hydra.run.dir=<bench>/old_s100          # and new_s100, old_str_s100, ...
uv run --with matplotlib python projects/planning_optimization/plot_time_per_replan.py <bench>
```
