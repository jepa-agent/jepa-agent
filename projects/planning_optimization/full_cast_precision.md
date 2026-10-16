# Whole-model bf16 planning

The setting `planner.precision=bf16-full` casts the world model's parameters to bf16
and casts the planner's inputs with them. It is the third value of the existing
precision option and extends autocast rather than replacing it. It is off by default,
and training is untouched.

It saves more time than autocast and **roughly halves peak memory where autocast
slightly raises it**. It also recorded the lowest success with the gradient planner,
0.733 → 0.673, which is the expected direction for reduced precision.

> **Compared against the same checkout at `precision=fp32`**, so the numbers below isolate the
> cast itself rather than any other difference on the branch.

## Memory saving over autocast

On the real checkpoint at batch 8, peak memory is **fp32 0.372 GB, autocast 0.386 GB,
full cast 0.252 GB**. Autocast raises the footprint, and casting the parameters
reverses that.

The likely reason is not confirmed. Autocast converts a chosen set of operations and
leaves the rest in fp32, so converted values can be held alongside the fp32 values
they came from. Casting the parameters can reduce the storage for some of those
activations instead. Confirming this would need allocation profiling.

The full cast is a different trade, not a better default. More of the computation runs
at reduced precision, so more precision is lost. That is why it is a separate opt-in.

## Caveats

The planner casts its own copy of the model. The world model it is given is shared
with reporting and test-time adaptation, which feed it fp32. The planner therefore
plans with a private bf16 copy and leaves the shared model in fp32. The copy is
refreshed from the shared model at every plan, so adaptation reaches it. Keeping the
fp32 original costs about one model's size, 0.22 GB for this checkpoint.

The memory figures below were measured with the cast applied to the shared model,
before the private copy existed. With the copy, peak memory is higher by about that
0.22 GB.

Casting the model alone crashes, because the observation pipeline still produces fp32.
The inputs must be cast too. The input cast depends on whether the model was
*actually* cast, not on the precision string. Off CUDA the setting has no effect and
the model stays fp32, so casting the inputs there would cause the same dtype mismatch.
Only floating tensors are cast, because the observation dictionary can carry integer
indices and boolean masks that a cast would corrupt.

The gradient planner showed the lowest observed success, 0.733 → 0.673 (−0.060). That
is the expected direction for reduced precision, as
[Planner sensitivity to the cast](#planner-sensitivity-to-the-cast) explains, and it is
reported as measured. Only closed loop was run, with no plan-once cells for this
setting. The setting is untested at other scales, with one checkpoint, one environment
and one card.

## Results

The comparison is against **this checkout at `precision=fp32`**, at seeds 100, 101 and
102 with 50 episodes each, so 150 episodes are pooled per cell. Each episode allows up
to 20 replans, with 5 environment steps per executed replan and a goal horizon of 25.

| Cell | Success off → on | Per seed (off / on) | s / episode-replan | Peak memory |
|---|---|---|---|---|
| MPC, CEM | 0.920 → 0.927 (+0.007) | 0.88/0.92/0.96 → 0.88/0.94/0.96 | 23.29 → 8.35 (**−64.1%**) | 13.2 → 6.7 GB (**−49.2%**) |
| MPC, GD | 0.733 → 0.673 (**−0.060**) | 0.70/0.72/0.78 → 0.66/0.68/0.68 | 2.87 → 0.97 (**−66.1%**) | 44.1 → 22.1 GB (**−49.9%**) |

### Comparison with autocast

Autocast and the full cast are two settings of one option. Each column below is
measured against its own fp32 baseline.

| | autocast (`bf16`) | full cast (`bf16-full`) |
|---|---|---|
| commit, each against its own fp32 baseline | [`dd029b8`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/dd029b8) | [`ac74862`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/ac74862) |
| success, CEM | 0.920 → 0.913 (−0.007) | 0.920 → **0.927** (+0.007) |
| success, GD | 0.733 → 0.700 (−0.033) | 0.733 → **0.673** (−0.060) |
| s / replan, CEM | 23.30 → 10.77 (−53.8%) | 23.29 → **8.35** (−64.1%) |
| s / replan, GD | 2.88 → 1.30 (−54.9%) | 2.87 → **0.97** (−66.1%) |
| peak memory, CEM | 13.2 → 13.7 GB (**+4.0%**) | 13.2 → **6.7** GB (−49.2%) |
| peak memory, GD | 44.1 → 48.4 GB (**+9.8%**) | 44.1 → **22.1** GB (−49.9%) |
| extra model in memory | no | the fp32 original, ~0.22 GB |

The two settings are alternatives, not additions. Under the full cast, autocast is
skipped because the weights are already bf16. The full cast is ahead on time and
memory in every cell, and behind on gradient-planner success.

## Planner sensitivity to the cast

Both settings cost success with GD, and neither does with CEM. The difference follows
from how each planner uses the numbers.

CEM only needs an ordering. It scores 200 candidates and keeps the best 30, so a
rounded score changes the outcome only when the error exceeds the gap at the elite
cut. Swapping two nearly identical candidates there barely moves the next sampling
distribution.

GD consumes the gradient itself. Reduced precision changes the activations that the
gradient is formed through, so it shifts the *descent direction* rather than a
comparison, at each of 100 sequential updates. The direction matters more than the
scale. Adam normalises by its own moment estimates, so a uniformly rescaled gradient
costs little, but a slightly rotated one does not.

bf16 keeps fp32's exponent range, and its relative precision is roughly constant, so
small gradient components are not preferentially lost. The damage comes from three
sources. Gradients are formed through activations and weights that are already rounded.
Cancellation occurs where two close values are differenced. Small updates are added
to much larger values.

The full cast costs more than autocast because casting the parameters rounds more of
the path the gradient flows through. Autocast leaves a chosen set of operations in
fp32. The optimiser is not the cause. The action tensor stays an fp32 leaf, so Adam's
moments and the update run in fp32, and only a bf16 copy enters the rollout.

Drops of this size are what a 25-step nonlinear rollout, optimised for 100 steps at
this learning rate, would be expected to show.

## Limits

Success differences are reported as measured, not as established costs. With 150
episodes per cell, a difference of a few episodes cannot be separated from run-to-run
variation. The per-episode outcomes that a paired comparison needs are not logged.

Peak memory is a maximum, not a mean. With the gradient planner the full cast did more
work, not less. It left more episodes active, 540 against the control's 492, which is
consistent with its lower success, so it is not credited for planning it skipped. All
runs are closed loop, with one checkpoint, one environment and one card.

## Recommended workloads

| | |
|---|---|
| **Turn it on when** | planning memory is the binding constraint, or throughput is and the search planner is in use — it is the only setting here that reduces the footprint |
| **Leave it off when** | the run is a reported result or a baseline others compare against |
| **You gain** | 64–66% less planning time; roughly half the peak memory |
| **You pay** | a second copy of the model in memory, ~0.22 GB here |
| **You may pay** | gradient-planner success: 0.733 → 0.673 here. The search planner showed no cost |
| **Setup cost** | none — one config value, no build step, no first-call penalty |

## Setup

| Setting | Value |
|---|---|
| Env / data | PushT, dataset goals |
| Episodes, seeds | 50 per seed; seeds 100, 101, 102 (150 pooled per cell) |
| Goal horizon | 25 |
| MPC | `plan_mpc`, up to 20 replans, 5 env steps per executed replan, `objective=staged` |
| CEM | `num_samples=200`, `topk=30`, `opt_steps=10`, `horizon_env_steps=25` |
| GD | `opt_steps=100`, `lr=0.1`, Adam + cosine, `horizon_env_steps=25` |
| Commits compared | [`ac74862`](https://github.com/agentic-learning-ai-lab/jepa-agent/commit/ac74862) at `precision=fp32` against the same commit at `precision=bf16-full` — the same checkout, so no code difference is in the comparison |
| Hardware | One A100 80 GB |
| Checkpoint | DINO-WM released PushT world model, converted: `pusht_wm.pt`, md5 `0f50e253f5dfe4b4f4acff4085fcd46b` |
| PyTorch / CUDA | 2.13.0+cu130 / 13.0 |
| TF32 matmul | Off, so the control is true full precision |
| Reporting | Off (`n_plot_samples=0 decode_for_viz=false save_latents=false`) |

## Re-run commands

Both columns come from commit `ac74862`, and only the precision value changes. This
command runs closed loop with CEM at seed 100 under the full cast.

```bash
uv run python projects/temporal-straightening/plan.py --config-name=plan_mpc \
  ckpt_path=<.../dinowm_checkpoints/converted/pusht_wm.pt> env=pusht dataset=pusht task_source=dset \
  goal_H=25 n_evals=50 seed=100 \
  planner=cem planner.horizon_env_steps=25 planner.num_samples=200 \
  planner.topk=30 planner.var_scale=1 planner.opt_steps=10 \
  '~planner.action_noise' '~planner.sample_type' '~planner.lr' \
  planner.precision=bf16-full \
  max_replans=20 agent.n_taken_env_steps=5 \
  objective=staged objective.alpha=1 objective.base=2 \
  agent=planner agent.per_sample=false agent.reuse_actions=true agent.adapt=null \
  n_plot_samples=0 decode_for_viz=false save_latents=false wandb.mode=disabled
```

For the control column, set `planner.precision=fp32` and keep everything else
identical.

The three `~planner.*` deletions are required at that commit. There `plan_mpc` carries
a GD-shaped planner block, so `action_noise`, `sample_type` and `lr` survive the
`planner=cem` group swap and reach the CEM planner, which rejects them. Code that
includes the issue #78 fix does not have these keys, so leave the deletions out there.

For GD, use `planner=gd planner.horizon_env_steps=25 planner.lr=0.1
planner.opt_steps=100 planner.sample_type=zero planner.action_noise=0
+planner.optimizer=adam +planner.use_cosine_scheduler=true`.
