# RL baselines on the rope env (rsl_rl: PPO and FlashSAC)

The number a world model plus a planner has to beat. Lives in
`jepa_agent.agents.rl_agents`, trained and scored on its own rather than through
`run_episode` — see "Why it is not a `BaseAgent`" below.

```bash
# on-policy
uv run --extra envs-rope --extra rl python -m jepa_agent.agents.rl_agents.train \
    --algo ppo --num-envs 64 --iterations 500

# off-policy
uv run --extra envs-rope --extra rl python -m jepa_agent.agents.rl_agents.train \
    --algo flashsac --num-envs 64 --iterations 500

tensorboard --logdir outputs/rope_rl
```

`--rope-model` pins the rope model; without it the env default (`mujoco_chain`)
applies. It is 2.3x faster per push than the `xpbd_chain` these runs were first
set up on, and a different trajectory distribution, so quote it alongside any
number you compare across runs (docs/envs/rope.md).

| | |
|---|---|
| algorithms | **rsl_rl**'s PPO (`OnPolicyRunner`) and **FlashSAC** (`OffPolicyRunner`) |
| observation | **privileged rope state**: the rope's `(x, y)` cloud, the goal's, and their difference, normalised over the workspace — `6 × rope_segments` dims (72 by default) |
| action | the env's own 4-D push primitive, `[-1, 1]⁴` mapped onto the workspace box |
| reward | potential-based: Chamfer closed by this push, in rope-lengths, plus a one-off bonus on first reaching `SUCCESS_CHAMFER_M` |
| episode | fixed horizon (20 pushes), every env reset together |
| throughput | ~8 push-steps/s at 32 worlds on one RTX 5090 |

## What this baseline is, and is not

It acts on the **privileged rope state**, not on the 224×224 frames a world-model
agent sees. That makes it an **oracle-state upper bound**, not a like-for-like
comparison. Pixel RL is a different and much larger sample budget; at the env's
cost it was not reachable before batching, and it is still a far bigger run.

Comparisons to a planner are therefore only fair through the env's own criterion
(`evaluate`, Chamfer < 2 cm) on the same goal distribution — not through returns,
which are an artefact of the shaping below.

## Why rsl_rl

The env is batched *inside the simulator* — N worlds in one Newton model — which
is exactly the shape rsl_rl is built for (it is the IsaacLab/legged-gym trainer).
So the adapter (`rsl_env.py`) is a currency change, numpy to torch and dict to
`TensorDict`, not a vectorization layer. In return we get two algorithms, the
run directory below, checkpoint/resume, and ONNX/JIT export, none of which is
ours to maintain.

FlashSAC is not in an rsl_rl release: it lives in leggedrobotics/rsl_rl **PR
#227**. `pyproject.toml` keeps the published dependency plain (`rsl-rl-lib>=5.4`)
and a `[tool.uv.sources]` override resolves it to the PR branch, with `uv.lock`
pinning the commit. **A wheel installed from an index therefore gets upstream
rsl_rl and PPO only** — FlashSAC needs this repo's lockfile. Delete the override
when the PR merges.

## The run directory

rsl_rl owns it, under `--out/<algo>-<timestamp>/`:

| | |
|---|---|
| `events.out.tfevents.*` | TensorBoard scalars, including `/rope/chamfer`, `/rope/closed`, `/rope/success_rate`, `/rope/diverged` |
| `model_<iter>.pt` | periodic checkpoints (`save_interval`), resumable with `--resume` |
| `resolved_config.json` | the exact train + env config the run used |
| `git/jepa-agent.diff` | the working-tree diff at launch — rsl_rl records it so a run is reproducible |
| `videos/rollout_<iter>.mp4` | a rendered episode every `--video-every` iterations, scene view beside the goal |

Videos are ours, not rsl_rl's: `learn()` has no per-iteration hook, so training
runs in chunks and records between them. A scalar curve cannot say *why* a rope
policy is stuck — whether it misses the rope, shoves it off the table, or nudges
it correctly but too slowly — and one rendered episode can. A failed render logs
and continues; it is never worth losing a run over.

## Other decisions worth knowing about

**Episodes are fixed-horizon and synchronous.** Per-env auto-reset would mean
restoring a subset of worlds, but `RopeScene.reset` re-homes every arm and clears
the solver history for the whole model — a partial reset would perturb the envs
meant to keep running. Fixed horizons cost on-policy PPO nothing, and the
adapter reports them as time-outs so off-policy bootstrapping stays correct too.

**The reward is potential-based**, paying the Chamfer *closed* per push rather
than `-chamfer` every step: the return stays bounded and the optimal policy is
unchanged. Its defining property — that rewards over an episode sum to the total
distance closed — is asserted as a test, because that is exactly where shaping
stops being shaping and becomes a different task.

## The start-clearance projection (important)

`sample_push_action` guarantees every *random* push begins at least
`START_CLEARANCE` (3.5 cm) from the rope — "the tool must not start inside it" —
so the env's contact solver has only ever been exercised on pushes that respect
it. **A policy has no such guarantee.** It can command a descent straight down
onto the rope, handing the solver a deep penetration; that drove the sim
non-finite 2 240 steps into the first training run.

So policy actions are projected clear of the rope before execution. This confines
the policy to the action set the env is actually tuned for, instead of leaving a
corner of the action box that detonates the simulator. The projection escapes
*perpendicular* to the rope axis and verifies the result — moving away from the
nearest segment instead slides along the rope and lands beside its neighbour.

It does mean the executed action is not always exactly the sampled one, which is
standard action projection but worth knowing when reading a trained policy.

## Divergence is survivable, not fatal

The sim fails stochastically (`docs/envs/rope.md`: XPBD and ADMM accumulate with
atomics, so a marginal contact state fails on some runs and not others). A
divergence abandons the episode, resets the batch, and increments
`task.diverged`; it does not kill the run and it is not scored, since paying a
penalty would teach the policy about the integrator rather than about the rope.

## Every termination is a time-out

The rope task has no absorbing state; episodes end because the horizon does.
rsl_rl distinguishes the two through `extras["time_outs"]` and uses it to
bootstrap the value at truncation. Omitting it would train the agent to believe
the world ends every `horizon` pushes — a silent, plausible-looking corruption,
so the adapter asserts it in a test.

`--logger wandb` switches the dashboard; the default is `tensorboard`.

## Why it is not a `BaseAgent`

`EpisodeView` deliberately exposes only frames, executed actions and verdicts —
privileged state never crosses that seam (`docs/design/agents.md`). A
state-based policy therefore cannot run inside `run_episode` without breaching
the design. It becomes expressible as an agent only if and when the baseline is
retrained from pixels.

## Open question: the rope leaves the workspace

Under *random* rollouts, 20–35% of pushes degenerate (the sampler's fallback,
because the rope has been pushed somewhere it cannot be approached) and 40–60% of
8-push rollouts end with the rope partly out of reach. A policy never calls that
sampler, so it has no fallback branch — but the underlying difficulty is real,
and a long-horizon episode can strand itself. Worth measuring per-rollout across
many seeds before reading too much into a success rate.
