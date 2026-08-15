# Agent design

How `jepa_agent.agents` structures acting. An **agent** is the acting entity:
it owns the episode loop **observe → plan (optional) → execute → adapt
(optional)**. Planners are optimizers an agent may use to choose actions;
reactive policies choose actions directly; test-time adaptation is the
agent's learning step. The evaluation layer hands the agent an *executor* and
scores what comes back — it never owns the loop.

```
eval layer      tasks.py ──► session ──► agent.rollout(executor, obs_0, goal)
                                │                       │
                                └── Executor ◄──────────┘   execute(chunk)
                                    (env + privileged state + scoring inside)

agents          BaseAgent.rollout:  reset ─► [ act ─► execute ─► adapt ]* ─► result
                    PlannerAgent.act = replan (GD/CEM)    PolicyAgent.act = π(obs, goal)

planning        planners/ = flat optimizers (no loop, no env)
```

## Design rules

1. **The loop belongs to the agent.** `BaseAgent.rollout` is the single
   implementation of observe/plan/execute/adapt. MPC is not a planner class —
   it is a planner-backed agent.
2. **Verbs on the agent, strategies underneath.** `reset`, `act`, `adapt` are
   agent methods (the override surface). `adapt`'s default delegates to a
   composable `Adaptation` strategy so the same adaptation works with any
   agent; an agent with bespoke learning overrides the verb itself.
3. **Privilege lives in the executor.** Executing requires the env, seeds,
   goal states, and success predicates. The agent holds the *authority* to
   execute but no *visibility* into env state — "the policy sees only
   observations" is structural, not a convention.
4. **Goals are format-open.** `Goal` variants are frozen dataclasses
   (`ObsGoal` now, `TextGoal` for language-conditioned agents). An agent
   declares what it accepts by raising `TypeError` on the rest, mirroring
   envs rejecting unsupported shift axes. New formats are new dataclasses,
   never protocol changes.

## The Agent (`agents/base.py`)

An agent works at the model stride — one action is a frameskip-flattened
block of env actions, normalized like the training data:

```python
class BaseAgent(ABC):
    chunk_len: int                          # actions per act() call
    adaptation: Adaptation                  # NullAdaptation when not learning

    def rollout(self, executor, obs_0, goal) -> EpisodeResult   # THE LOOP (final)
        # reset(goal); repeat: act -> executor.execute -> adapt, feeding each
        # Feedback's last frame back as the next obs, until executor.finished()
        # or should_stop() or max_chunks.

    # verbs — the override surface
    def act(self, obs) -> Tensor            # (B,1,...) -> (B, chunk_len, action_dim);
                                            #   abstract: plan step / policy forward
    def reset(self, goal) -> None           # fresh episodes; default body begins
                                            #   the adaptation's episode scope
    def adapt(self, chunk, feedback) -> dict | None
                                            # default: adaptation.on_feedback(...)
    def should_stop(self) -> bool           # optional self-termination
```

`EpisodeResult(actions (B,T,action_dim), action_len (B,), logs)` is the
scoring contract the evaluation layer consumes.

Concrete agents:

- `PlannerAgent(planner, chunk_len, reuse_actions, adaptation)` — `act`
  replans with a flat planner (GD/CEM), warm-started from the unexecuted tail
  of the previous plan. Frozen MPC is `PlannerAgent(gd)`; AdaJEPA is
  `PlannerAgent(gd, adaptation=...)` — the experiment arm is a constructor
  argument, not a class.
- `PolicyAgent(policy, chunk_len, adaptation)` — `act` is a forward pass
  (lands with goal-conditioned behavior cloning).

## Adaptation (`agents/adaptation.py`)

```python
class Adaptation(Protocol):
    def begin_episode(self) -> None         # restore weights + clear buffers;
                                            #   continual learners keep state here
    def on_feedback(self, chunk, feedback) -> dict | None
                                            # learn from the executed segment

class NullAdaptation: ...                   # both no-ops; the default
```

Because the feedback hook is a verb on every agent, adaptation composes with
any action source — a self-finetuning policy is `PolicyAgent(π,
adaptation=...)`. The AdaJEPA implementation (the existing `AdaJEPATrainer`
mechanics behind a replay-buffer/cadence strategy) lands with the migration.

## Executor (`agents/executor.py`)

```python
@dataclass
class Feedback:
    obs: ObsDict          # env-stride segment, chunk_len*frameskip + 1 frames
    actions: Tensor       # the chunk actually executed (done rows masked to zero)
    done: np.ndarray      # (B,) cumulative success, computed inside
    step: int             # 0-based chunk index

class Executor(Protocol):
    frameskip: int
    action_dim: int
    def execute(self, chunk) -> Feedback    # mask done rows, denormalize,
                                            #   unflatten frameskip, step/replay
                                            #   the env, score, record
    def finished(self) -> bool              # all episodes done
    def action_len(self) -> np.ndarray      # (B,) steps-to-success bookkeeping
```

Implementations are evaluation-protocol specific: a replay executor for the
paper protocol (each chunk re-simulates the cumulative prefix from the
episode start), an incremental executor for online control (robot,
continual-learning streams) later. Agents never change across them.

## Assembly

Batched evaluation: build one executor from the sampled tasks
(`planning/tasks.py`) and call `agent.rollout` once. The per-sample AdaJEPA
protocol (independent adaptation per trajectory) is a plain loop building a
fresh batch-1 executor per task — fresh weights per trajectory fall out of
`rollout`'s `reset(goal)`; reports assemble from `EpisodeResult.logs`.

Config: an `agent` group (`agent=planner|adajepa`, later `agent=gcbc`)
composes the `planner` group (`planner=gd|cem`), replacing the composite
`planner=adajepa_gd`-style names.

## Status and migration

This package currently defines the interfaces plus `PlannerAgent`; the
existing MPC planner classes remain the production path. The migration —
executors, the session driving agents, retiring `MPCPlanner`/
`AdaJEPAMPCPlanner`, and the `agent` config group — follows separately,
gated on bitwise parity with the current planners (actions, `action_len`,
adapted weights, per-iteration losses) plus one cluster eval-cell re-run.
