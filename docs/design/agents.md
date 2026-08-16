# Agent design

How `jepa_agent.agents` structures acting. An **agent** is the acting entity:
its behavior in the episode loop **observe → plan (optional) → execute →
adapt (optional)** is expressed through its verbs, and the loop itself is a
stateless driver, `run_episode`, that alternates those verbs with the
executor. Planners are optimizers an agent may use to choose actions;
reactive policies choose actions directly; test-time adaptation is the
agent's learning step. The evaluation layer calls the driver and summarizes
the episode — it never rewrites the loop.

Three words for three things: the world model **imagines** (`wm.rollout`,
inside `act`), the executor **executes** one chunk, and **`run_episode`**
alternates them.

```
eval layer   tasks.py ──► session ──► run_episode(agent, executor, obs_0, goal, max_replans)
                                          │
agents          reset ─► [ act ─► execute ─► adapt ]* ─► BatchEpisode
                 verbs on the agent        │
                                       Executor (env + privileged state + scoring inside)

planning     planners/ = flat optimizers (no loop, no env)
```

## Design rules

1. **Agents are verbs; the loop is a driver.** `reset`, `act`, `adapt`,
   `should_stop` are the agent's override surface — everything semantic about
   plan/execute/adapt cadence lives in them (`n_taken_actions` = actions
   executed per replan, the adaptation strategy sets the learning cadence). The loop has
   no state of its own, so it is a module-level function next to the episode
   object, not a method: giving it to the executor would invert authority,
   giving it to the eval layer as bespoke code is how the old codebase
   tangled. MPC is not a planner class — it is a planner-backed agent driven
   by `run_episode`.
2. **The episode is explicit.** Loop state — executed actions, done flags,
   the latest observation — lives in a `BatchEpisode` the driver holds, the
   executor replays from, and `act` reads. No hidden cumulative prefix inside
   the executor, no ad-hoc lists inside the loop.
3. **Privilege lives in the executor.** Executing requires the env, seeds,
   goal states, and success predicates. The agent holds the *authority* to
   execute but no *visibility* into env state — "the policy sees only
   observations" is structural, not a convention. Only universal verbs are on
   the executor protocol; protocol metrics (steps-to-success) are derived in
   the episode.
4. **Goals are format-open.** `Goal` variants are frozen dataclasses
   (`ObsGoal` now, `TextGoal` for language-conditioned agents). An agent
   declares what it accepts by raising `TypeError` on the rest, mirroring
   envs rejecting unsupported shift axes. New formats are new dataclasses,
   never protocol changes.

## The episode (`agents/episode.py`)

An agent works at the model stride — one action is a frameskip-flattened
block of env actions, normalized like the training data:

```python
class BatchEpisode:                     # loop state, agent-visible
    actions: Tensor                     # (B, max_replans*n_taken_actions, action_dim),
                                        #   preallocated, index-written per chunk
    executed: Tensor                    # (B, step*n_taken_actions, action_dim) view
    done: np.ndarray                    # (B,) cumulative success
    action_len: np.ndarray              # (B,) steps-to-success, derived from
                                        #   the done flips (np.inf if never)
    step: int                           # chunks executed
    last_obs: ObsDict                   # (B, 1, ...) latest env observation
    logs: list[dict]                    # one dict per chunk
    def record(self, feedback) -> None  # append one executed chunk

@dataclass
class Feedback:                         # transient, consumed by adapt
    obs: ObsDict                        # env-stride segment, n_taken_actions*frameskip+1
                                        #   frames incl. the frame acted on
    actions: Tensor                     # the chunk actually executed — done rows
                                        #   run the env NO-OP (env-space zero), stored
                                        #   as normalize(0_env), NOT the normalized-
                                        #   space zero tensor (replay must denormalize
                                        #   back to exactly what the env ran)
    done: np.ndarray
    step: int

def run_episode(agent, executor, obs_0, goal, max_replans) -> BatchEpisode:
    # reset(goal); then act -> execute -> record -> adapt, until the executor
    # reports all episodes done, the agent stops itself, or the budget runs out.
    # max_replans is the caller's evaluation budget, not an agent property.
```

Everything in the episode is data the agent produced or already saw — the
privilege boundary is unchanged. Obs retention is deliberately minimal (the
last frame); env-stride visual history belongs to executor-side recording.

Batched lockstep and momentum: episodes in a batch finish at different times,
and finished rows keep executing the zero action so shapes stay aligned. The
padding is the env's no-op (its zero action) — least-perturbing, **not a
freeze**: under momentum the state keeps evolving. This is sound because success is *sticky* (`done` is
cumulative) and scored at first reach: `action_len` freezes the success step
and all metrics slice there, so post-success drift appears in videos but in no
number. Envs defining success as reach-*and-stay* would need a different
`eval_state` criterion, not a different loop. Padded steps also never reach
adaptation under the paper protocol, which runs batch-1 episodes per task.

## The agent (`agents/base.py`, `agents/planner.py`)

```python
class BaseAgent(ABC):
    n_taken_actions: int                # actions executed PER REPLAN (one act() call)
    adaptation: Adaptation              # NullAdaptation when not learning

    def act(self, episode) -> Tensor    # (B, n_taken_actions, action_dim); abstract.
                                        #   Reactive agents read episode.last_obs;
                                        #   history-conditioned agents read the
                                        #   executed ground truth — each agent is
                                        #   explicit about what it reads
    def reset(self, goal) -> None       # fresh episodes; default body begins the
                                        #   adaptation's episode scope; subclasses
                                        #   raise TypeError on unsupported goals
    def adapt(self, chunk, feedback) -> dict | None
                                        # default: adaptation.on_feedback(...)
    def should_stop(self) -> bool       # optional self-termination
```

`act(episode)` rather than `act(obs)` for a correctness reason: what the
agent proposed and what was executed differ (done rows are masked), and the
executed ground truth must reach the next `act` for history-conditioned
policies (transformer BC, VLA-style) — not be stashed inside `adapt`, which
is a learning hook, not memory.

Concrete agents:

- `PlannerAgent(planner: PlannerLike, n_taken_actions, reuse_actions, adaptation)`
  — `act` replans from `episode.last_obs`, warm-started from the unexecuted
  tail of the previous plan (the memo is about the future, so it stays
  private to the agent). `PlannerLike` is the typed seam: `plan(obs_0, obs_g,
  actions=None, step=None)` plus `horizon`; GD/CEM satisfy it. Frozen MPC is
  `PlannerAgent(gd)`; AdaJEPA is `PlannerAgent(gd, adaptation=...)` — the
  experiment arm is a constructor argument, not a class.
- `PolicyAgent(policy, n_taken_actions, adaptation)` — `act` is a forward pass
  (lands with goal-conditioned behavior cloning).

## Adaptation (`agents/adaptation.py`)

```python
class Adaptation(Protocol):
    def begin_episode(self) -> None     # restore weights + clear buffers;
                                        #   continual learners keep state here
    def on_feedback(self, chunk, feedback) -> dict | None

class NullAdaptation: ...               # both no-ops; the default
```

Batch semantics, decided here: a strategy sees the episode's **pooled** batch
feedback. The AdaJEPA paper protocol adapts each trajectory independently —
that is a *driver-level* choice (batch-1 episodes per task), not a strategy
feature. The AdaJEPA implementation (the existing `AdaJEPATrainer` mechanics
behind a replay-buffer/cadence strategy) lands with the migration.

## Executor (`agents/executor.py`)

```python
class Executor(Protocol):
    frameskip: int
    action_dim: int
    def execute(self, episode, chunk) -> Feedback
        # mask done rows to the normalized env zero action, denormalize,
        # unflatten the frameskip, step the env — or replay episode.executed
        # plus the chunk from the episode start — score success, record
    def finished(self) -> bool
```

Implementations are evaluation-protocol specific: a replay executor for the
paper protocol, an incremental executor for online control (robot,
continual-learning streams) later. Agents never change across them.

## Assembly

Batched evaluation: sample tasks (`planning/tasks.py` — sources `dset`,
`random_action`, `random_state`, `file`, `segments`; planning objectives
`last`/`all`/`staged` — both registries, a new entry is a function plus a
config), build one executor, call `run_episode` once, summarize the returned
episode (`final_eval/*` metrics, videos). The per-sample AdaJEPA protocol is
a plain loop building a fresh batch-1 executor per task — fresh weights per
trajectory fall out of `reset(goal)`; reports assemble from
`BatchEpisode.logs`.

Config: an `agent` group (`agent=planner|adajepa`, later `agent=gcbc`)
composes the `planner` group (`planner=gd|cem`), replacing the composite
`planner=adajepa_gd`-style names; `n_taken_actions` lives there. Follow-up, agreed
in review: the world-shape facts (`frameskip`, raw action dim, the `(f d)`
flatten, action normalization — and with them "the zero action, normalized")
consolidate into one shared `ActionSpaceSpec` config node that executor,
planner, and agent all derive from.

## Status and migration

This package currently defines the interfaces plus `PlannerAgent`; the
existing MPC planner classes remain the production path. The migration —
executors, the session driving agents, retiring `MPCPlanner`/
`AdaJEPAMPCPlanner`, and the `agent` config group — follows separately,
gated on bitwise parity with the current planners (actions, `action_len`,
adapted weights, per-iteration losses; including a nonzero-action-mean case
for the zero-action masking) plus one cluster eval-cell re-run.
