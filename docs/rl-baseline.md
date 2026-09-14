# RL baseline (PPO) on the rope env

The number a world model plus a planner has to beat. Lives in
`jepa_agent.agents.rl_agents`, trained and scored on its own rather than through
`run_episode` — see "Why it is not a `BaseAgent`" below.

```bash
uv run --extra envs-rope python -m jepa_agent.agents.rl_agents.train \
    --num-envs 64 --total-steps 200000
```

| | |
|---|---|
| algorithm | PPO — clipped surrogate, GAE(λ), separate value trunk, state-independent log-σ |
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

## Three decisions worth knowing about

**PPO is written out, not pulled in.** The env is batched *inside the simulator*
(N worlds in one Newton model), which is already the synchronous `(num_envs, …)`
shape PPO consumes. A third-party trainer would need a gymnasium shim costing
about as much code as the algorithm, plus a dependency and a lock entry. PPO also
has no replay buffer, target network or entropy auto-tuning to get subtly wrong.

**Episodes are fixed-horizon and synchronous.** Per-env auto-reset would mean
restoring a subset of worlds, but `RopeScene.reset` re-homes every arm and clears
the solver history for the whole model — a partial reset would perturb the envs
meant to keep running. Fixed horizons cost PPO nothing.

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

## Logging

Every update writes one line to stdout and one JSON object to
`<out>/train_log.jsonl` (env steps, mean reward, success rate, median Chamfer,
steps/s). A W&B dashboard is opt-in through the repo's usual `wandb.*` keys:

```bash
... --wandb-mode online --wandb-project <project>
```

Project and entity are flags with no defaults, so nothing is hardcoded and the
default stays `disabled`, matching `configs/config.yaml`.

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
