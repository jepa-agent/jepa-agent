# Fused attention

**Change**: the world-model predictor's attention runs as one fused PyTorch kernel
instead of four hand-written steps (score, mask, normalise, weight). Same maths,
different execution.

**Result**: about a third less time and roughly half to two-thirds less memory, in
every cell, with pooled success unchanged. The largest win of the four changes
measured.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `MPC` allows up to 20
replans with 5 env steps per executed replan; `plan-once` is 1 replan, 25 steps.

| Cell | Success `main` → this | Per seed | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.920 (+0.000) | 0.92/0.96/0.88, identical | 23.29 → 15.90 (**−31.7%**) | 13.2 → 4.0 GB (**−69.3%**) |
| MPC, GD | 0.733 → 0.733 (+0.000) | 0.78/0.70/0.72 → 0.80/0.68/0.72 | 2.88 → 1.91 (**−33.6%**) | 44.1 → 20.9 GB (**−52.6%**) |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78, identical | 23.30 → 15.94 (**−31.6%**) | 13.2 → 4.0 GB (**−69.4%**) |
| Plan-once, GD | 0.533 → 0.533 (+0.000) | 0.58/0.48/0.54, identical | 2.85 → 1.88 (**−33.9%**) | 44.1 → 20.9 GB (**−52.6%**) |

- **memory is the bigger prize**: GD's peak drops 44.1 → 20.9 GB, freeing ~23 GB;
  CEM's 13.2 → 4.0 GB. Both arms already fit the 80 GB card, so nothing was
  failing — what changes is headroom for more candidates, or a smaller card
- **MPC/GD is the only cell whose per-seed success differs** (0.78/0.70/0.72 →
  0.80/0.68/0.72), moving in both directions and pooling to the same rate. The
  other three match seed for seed
- **the saving holds without re-planning**, so it is not an artefact of the loop

## Which kernel runs

- **measured, not inferred**: torch 2.13 exposes no way to ask which backend it
  would pick, so an earlier guessed answer was discarded. A predictor-sized
  attention call is profiled and identified from the GPU op that executes; the
  check refuses to report on zero or multiple matches
- **result**: the memory-efficient implementation, at both precisions

## Agreement at the kernel, measured separately

Distinct from the planning figures below, and easy to confuse with them.

- **full precision**: measured maximum absolute difference of **1.2e-07** between
  the fused and manual outputs in eval mode — a maximum over the tensors
  `test_fused_attention_matches_the_manual_computation` exercises, not a
  guaranteed bound
- **reduced precision**: the same tensor-level comparison is about **3.4e-03**,
  roughly 28,000x larger, so the full-precision figure must not be read as
  covering bf16
- both are recorded in `CHANGELOG.md` and that test's docstring

## Does it change planner outputs?

Relative difference in mean final `state_dist` versus `main`:

| Planner | How it uses the model | Plan-once | MPC |
|---|---|---|---|
| CEM | forward only | 1.5e-08 | 1.7e-09 |
| GD | differentiates through it | **5.3e-03** | **2.9e-02** |

- **CEM**: the mean agrees to six decimal places (37.905530 plan-once, 87.306023
  MPC). Close, not identical — the relative difference is small but nonzero.
  **These figures are seed 100 alone**; the metrics table further down reports
  three-seed means, which is why its numbers differ
- **GD**: differs in the first decimal, and the gap grows ~5x under MPC, which
  allows up to twenty replans rather than one
- **likely reason, untested**: CEM only runs the model forward and a difference
  this small did not reorder its candidate ranking in these runs; GD
  differentiates through the model 100 times per plan, so it enters every step.
  Whether the cause is the fused kernel's derivative or forward differences
  propagating into the gradients is **not tested**. Separating them requires a
  controlled forward/backward comparison at fixed inputs; a shortened planner run
  would not do it, because a different forward changes the backward's inputs
- **pooled GD success did not worsen** (0.733 → 0.733 MPC, 0.533 → 0.533
  plan-once), but per seed it moves both ways under MPC. This is about agreement,
  not about planning quality

## Other metrics logged

Three-seed means. Lower `state_dist` is better.

| Cell | mean final `state_dist` | s / opt round | final planning loss | peak reserved |
|---|---|---|---|---|
| MPC, CEM | 78.68 → 78.68 | 44.99 → 30.71 | 0.084 → 0.084 | 13.79 → 4.46 GB |
| MPC, GD | 50.86 → 52.68 | 0.707 → 0.467 | 1.218 → 1.239 | 46.57 → 21.33 GB |
| Plan-once, CEM | 42.71 → 42.71 | 116.5 → 79.7 | 0.170 → 0.170 | 13.79 → 4.46 GB |
| Plan-once, GD | 47.10 → 47.24 | 1.423 → 0.940 | 13.053 → 12.883 | 46.57 → 21.32 GB |

- **CEM matches to the precision shown** on every quality metric — the table is
  rounded, so this is agreement at that resolution, not exactness; GD moves slightly in both
  directions (`state_dist` worse, final loss better at plan-once), consistent
  with the numerical divergence above rather than a quality trend
- **reserved memory falls as far as allocated does**, so the saving is real and
  not an allocator artefact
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
- an arithmetic yardstick, not a test and not a claim of equivalence. All four
  deltas are 0.000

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
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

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
- **timing metric**: `s / episode-replan` is `t_act_s` summed over replans divided
  by `n_active` summed over the same replans, both in `per_iter_logs.json`
