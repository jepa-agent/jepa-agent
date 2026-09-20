# Reduced-precision planning

**Change**: planning rollouts can opt in to bf16 autocast for the world model's
arithmetic. Off by default; training untouched.

**Result**: the biggest time saving of any change measured — roughly half —
but **unlike encode-once and fused attention it is not a free win**. Read the
caveats before switching it on.

> **Measured in isolation.** Earlier figures on this branch came from four changes
> stacked together and cannot be decomposed per change. The branch now carries
> this change alone against unmodified `main`; the old numbers do not carry over.

## Caveats — why this is not a free win

- **success moves down in three of four cells**: pooled deltas −0.007, −0.033,
  +0.000, −0.020. Every absolute value is under its cell's reference value, but
  **three of four are negative and none is positive.** This is the only one of the
  four changes with that pattern
- **the single-seed screen was worse still**: at seed 100 the deltas were 0.00,
  −0.08, −0.02, −0.08. Three seeds shrink the pattern — plan-once/CEM reaches
  exactly +0.000 — but MPC/CEM, MPC/GD and plan-once/GD stay negative
- **peak memory RISES**, 4.0% CEM (+0.5 GB) and 9.8% GD (+4.3 GB). The increase
  is measured; the cause is **not traced**. A plausible explanation is bf16 copies
  living alongside the fp32 values they were cast from, but autocast does not
  cache every value that way, and the two increases differ by more than a common
  cast cache would suggest. Treat it as unexplained. Either way, anyone enabling
  this for a memory saving will not get one here
- **numerical agreement degrades sharply**: the tensor-level attention comparison
  is ~1.2e-07 at full precision and **~3.4e-03 under bf16**, roughly 28,000x
  larger. A full-precision agreement figure must not be read as covering bf16
- **the fp32 objective cast does not undo this**: latents arrive already rounded,
  so casting them back cannot recover what they lost. It only keeps the
  objective's own reduction and ranking off bf16
- **untested at other scales**: one checkpoint, one env, one card

**Suggested use**: keep it opt-in and off by default, as it is. Reasonable where
planning throughput matters more than the last point of success rate; not
reasonable as a silent default.

## Results

Seeds 100/101/102, 50 episodes each (150 pooled per cell). `MPC` allows up to 20
replans with 5 env steps per executed replan; `plan-once` is 1 replan, 25 steps.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.913 (−0.007) | 0.92/0.96/0.88 → 0.92/0.96/0.86 | 23.29 → 10.77 (**−53.8%**) | 13.2 → 13.7 GB (**+4.0%**) |
| MPC, GD | 0.733 → 0.700 (**−0.033**) | 0.78/0.70/0.72 → 0.70/0.68/0.72 | 2.88 → 1.30 (**−54.8%**) | 44.1 → 48.4 GB (**+9.8%**) |
| Plan-once, CEM | 0.700 → 0.700 (+0.000) | 0.68/0.64/0.78 → 0.66/0.68/0.76 | 23.30 → 10.79 (**−53.7%**) | 13.2 → 13.7 GB (+4.0%) |
| Plan-once, GD | 0.533 → 0.513 (−0.020) | 0.58/0.48/0.54 → 0.50/0.52/0.52 | 2.85 → 1.28 (**−55.0%**) | 44.1 → 48.4 GB (+9.8%) |

- **largest absolute saving of any cell**: 12.5 s off each episode-replan in
  MPC/CEM (23.29 → 10.77)
- **mechanism**: narrower numbers do not reduce the operation count; they can raise
  throughput on hardware with reduced-precision units, which here shows up as
  roughly half the measured time
- **for scale**: the baseline's own spread across these seeds is 0.88–0.96 on
  MPC/CEM, wider than any delta in the table

## Reference values, and what they are not

- the ± figures come from an **unpaired** two-proportion formula (1.96 SE at n=150):
  0.061 MPC/CEM, 0.100 MPC/GD, 0.104 and 0.113 plan-once
- the **formula** was fixed before the results; its **values** depend on the observed
  baseline rate, so they were not knowable in advance
- the comparison is structurally **paired** — a seed gives both arms the same
  episodes — but no per-episode outcomes are logged, so the within-pair covariance
  is unknown and these values do not describe this design's sensitivity
- an arithmetic yardstick, not a test and not a claim of equivalence. Nothing here
  shows the three negative deltas are zero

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
| TF32 matmul | Off, so the baseline is true full precision |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run

Run every cell at seeds 100, 101 and 102, from this checkout and from `main`, then
pool. Add `planner.precision=bf16` for the reduced-precision arm, leave it off for
the baseline. One seed reproduces one column only.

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
