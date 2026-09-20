# Encode the starting observation once per plan

**Change**: each replan encodes the episode's starting observation once and reuses
it for every candidate, instead of copying the pixels per candidate and encoding
all the copies. The candidates are identical at that point.

**Result**: faster everywhere, success identical to `main` at every seed. **No
success-rate downside found** — but see the +16 MB, the non-exact MPC output, and
GD's unanalysed numerical agreement below.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `MPC` allows up to 20
replans with 5 env steps per executed replan; `plan-once` is 1 replan, 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 22.10 (**−5.1%**) | +16 MB |
| MPC, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72, identical | 2.88 → 2.81 (−2.3%) | +16 MB |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 22.13 (**−5.0%**) | +16 MB |
| Plan-once, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 2.77 (−2.6%) | +16 MB |

- **success is identical, not merely close**: same rate in all four cells at every
  seed, and the same per-replan `n_active` sequence
- **CEM gains more than GD**: CEM scores 200 candidates per replan, so the removed
  repeat-encoding is a bigger share; a GD replan is ~8x cheaper to begin with
- **+16 MB**: the cached encoding, held for the length of a plan

## Numerical agreement (measured with CEM only)

- **plan-once**: exact
- **MPC**: not exact — mean final `state_dist` 86.3157 vs 87.3060, relative 1.1e-02.
  **These two are seed 100 alone**, at full precision, which is where the trace
  below was done; the metrics table further down gives three-seed means and so
  carries different values
- **cause, traced**: the encoder's output depends on how many images are encoded
  together. Batch 7–50 match batch 200 exactly; **batch 4 does not**. Padding a
  batch of 4 up to 200 and slicing back reproduces the old result exactly, which
  makes batch shape the cause rather than a correlate
- **who is affected**: only the 4 episodes that never succeed, over the last ten
  replans, where the active set has shrunk to 4
- **ruled out**: no batch-statistics normalisation layer is active, the model is in
  eval mode, and the rollout is unchanged under a deliberately awkward memory layout
- **GD**: success and `n_active` are unchanged, but its numerical agreement was not
  separately analysed — nothing above covers it

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| MPC, CEM | 78.68 → 78.33 | 44.99 → 42.68 | 0.084 → 0.084 | 13.79 → 13.71 GB |
| MPC, GD | 50.86 → 50.86 | 0.707 → 0.691 | 1.218 → 1.218 | 46.57 → 46.57 GB |
| Plan-once, CEM | 42.71 → 42.71 | 116.5 → 110.7 | 0.170 → 0.170 | 13.79 → 13.71 GB |
| Plan-once, GD | 47.10 → 47.10 | 1.423 → 1.386 | 13.053 → 13.053 | 46.57 → 46.57 GB |

- **the optimiser's work looks unchanged at this resolution**: final planning loss
  matches to three decimals everywhere and `state_dist` matches to two except
  MPC/CEM, which moves 78.68 → 78.33 — the already-failed episodes whose drift is
  traced above. Matching a rounded table is not exactness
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
- they are an arithmetic yardstick, not a test and not a claim of equivalence.
  Here it hardly matters: every delta is exactly 0.000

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
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`), or the run measures video generation |

## Re-run

Run every cell at seeds 100, 101 and 102, from this checkout and from `main`, then
pool. One seed reproduces one column only.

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
