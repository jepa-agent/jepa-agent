# Agent design

An **agent** is the acting entity of `jepa_agent.agents`: the episode loop
**observe → plan (optional) → execute → adapt (optional)**, expressed through
verbs on the agent. The loop itself is a stateless driver, `run_episode`,
that alternates those verbs with a goal-conditioned env. Planners are
optimizers an agent may use to choose actions; policies choose actions
directly; test-time adaptation is the agent's learning step. The evaluation
layer calls the driver and summarizes the episode.

```
eval layer   tasks.py ──► env.prepare(seed, state_0, goal) ──► run_episode(agent, env, obs_0, goal, spec, budget)
                                          │
agents          reset ─► [ act ─► mask·to_env ─► env.step ─► record ─► adapt ]* ─► BatchEpisode
                 verbs on the agent                │
                                       Env (sim state · seeds · goal · success scorer inside)

planning     planners/ = flat optimizers (no loop, no env)
```

## Design rules

1. **Agents are verbs; the loop is a driver.** `reset`, `act`, `adapt`,
   `should_stop` are the agent's override surface; everything semantic about
   the cadence lives in them (`n_taken_fs_actions` per replan, the adaptation
   strategy's learning schedule). The loop has no state of its own, so it is
   a module-level function — owned by neither the env nor the eval
   layer. MPC is not a planner class; it is a planner-backed agent driven by
   `run_episode`.
2. **The episode is explicit.** Loop state — executed actions, observed
   frames, done flags — lives in a `BatchEpisode` the driver holds and `act`
   reads. Its eval bookkeeping (`done`, `fs_actions_to_success`, `logs`) is
   off-limits to agents by convention.
3. **Privilege lives in the env.** The episode triple — seed, init state,
   goal — binds at `prepare`; sim state, goal, and the success scorer stay
   inside; `step` strips states and infos, and `success` is the task's
   deliberate 1-bit disclosure (the legacy loop consumed it too, for masking
   and early stop). Metrics (`fs_actions_to_success`) are derived in the
   episode.
4. **Goals are format-open, at both seams.** Agent-side, `Goal` variants
   are frozen dataclasses (`ObsGoal`, `TextGoal`, ...) and an agent raises
   `TypeError` on formats it doesn't accept. Env-side, `prepare`'s goal is
   likewise open — a privileged state vector today, an instruction or image
   for future task envs — and each env accepts what it can score.

## Time scales

Three time scales, three words:

| unit | meaning | conversions |
| --- | --- | --- |
| **env step** | one raw simulator step, consuming one **env action** | `frameskip` env steps = 1 fs action |
| **frameskip action** (fs action) | `frameskip` consecutive env actions flattened into one normalized vector — the agent's atomic action, one predictor step | `action_dim = env_action_dim * frameskip` |
| **replan** | the decision *event* between executed blocks | `replan_idx`, `num_replans`, `max_replans` |

A replan is an event, not a duration: the planner imagines
`horizon_fs_actions` ahead and the agent executes only the first
`n_taken_fs_actions` — receding-horizon MPC's prediction horizon vs. applied
moves.

Units live in the names: scalar counts carry a unit tag (`*_fs_actions` /
`*_env_steps`), so the same base name can exist at both strides
(`max_replans` vs. `max_env_steps`; `n_taken_fs_actions` vs. the env-step
config key `n_taken_env_steps`). Tensors keep plain names (`actions`,
`executed`) and are always frameskip actions; bare `frameskip` is always the
integer ratio. Each side speaks its native currency — the model side
normalized fs actions, the env raw env actions — and `ActionSpaceSpec`
(`jepa_agent/agents/action_space.py`) is the single converter, applied at the
driver seam:

```python
@dataclass(frozen=True)
class ActionSpaceSpec:              # world-shape facts + the conversions
    frameskip: int                  # env steps per fs action
    env_action_dim: int
    action_mean, action_std         # (env_action_dim,), env stride
    action_dim                      # = env_action_dim * frameskip
    fs_noop                         # the env NO-OP in model currency:
                                    #   normalize(0_env) tiled, NOT the zero tensor
    def to_env(fs) / to_fs(env)     # (B,T,f*d) normalized <-> (B,T*f,d) raw
    def to_fs_count(n_env_steps)    # exact divide or raise, never a silent floor
    def mask_done(actions, done)    # done rows := fs_noop
```

This is *not* Atari-style action repeat: the `frameskip` env actions are
distinct, not one action repeated. "Action chunk" is used informally only —
ACT/RTC mean one inference's full output, the AdaJEPA paper the executed
block — so no precise name uses it. `fs_actions_to_success` counts frameskip
actions until first success; the planner API's `step=` is the 0-based replan
index.

## The episode (`agents/episode.py`)

```python
class BatchEpisode:                     # the driver's ledger, agent-readable
    actions: Tensor                     # (B, capacity_fs_actions, action_dim),
                                        #   preallocated, cursor-written per replan —
                                        #   cadence-agnostic: record() appends whatever
                                        #   block length actually ran
    obs: ObsDict                        # (B, capacity_fs_actions + 1, ...) per key,
                                        #   preallocated; frame t = the observation
                                        #   after t executed fs actions (frame 0 = obs_0)
    executed: Tensor                    # (B, num_fs_actions, action_dim) view
    observed: ObsDict                   # (B, num_fs_actions + 1, ...) view — what
                                        #   history-conditioned agents read
    last_obs: ObsDict                   # (B, 1, ...) view: the latest frame
    done: np.ndarray                    # (B,) STICKY success — the episode ORs the
                                        #   env's instantaneous verdicts
    fs_actions_to_success: np.ndarray   # (B,) frameskip actions until first success,
                                        #   derived from done flips (np.inf if never)
    num_replans: int                    # decisions taken (= blocks executed) so far
    num_fs_actions: int                 # frameskip actions executed so far
    logs: list[dict]                    # one dict per replan
    def record(self, executed, feedback) -> None
                                        # append one executed block; obs subsampled
                                        #   [::frameskip]; done |= feedback.success

def run_episode(agent, env, obs_0, goal, spec, *,
                max_replans=None, max_env_steps=None) -> BatchEpisode:
    # reset(goal); then per replan: proposed = act(episode);
    # executed = spec.mask_done(proposed, episode.done)    # done rows -> env no-op
    # feedback = env.step(spec.to_env(executed))           # env currency in, Feedback out
    # record(executed, feedback); adapt(executed, feedback) —
    # until every episode has succeeded, the agent stops itself, or the budget
    # runs out. The env must already be prepared by the caller. Budget in
    # either unit: max_env_steps must be a whole number of replans, and both
    # must agree exactly when given together — anything else raises.
```

Everything model-facing in the episode is data the agent produced or already
saw; its eval bookkeeping is convention-guarded (rule 2). Observations are
retained at the frameskip stride (`record` subsamples the env-stride feedback
segment); env-stride history is transient in `Feedback`.

Batched lockstep: episodes in a batch finish at different times, and finished
rows keep executing the env's no-op (driver-masked) so shapes stay aligned.
Under momentum the state keeps drifting and the env's instantaneous verdict
may flip back off, but the episode's `done` is sticky and scored at first
reach — `fs_actions_to_success` freezes the point every metric slices at, so
post-success drift appears in videos but in no number. Reach-*and-stay*
success would be a different `eval_state` criterion, not a different loop.
The paper protocol runs batch-1 episodes, so padded steps never reach
adaptation.

## The agent (`agents/base.py`, `agents/planner.py`)

```python
class BaseAgent(ABC):
    n_taken_fs_actions: int             # frameskip actions executed PER REPLAN
    adaptation: Adaptation              # NullAdaptation when not learning

    def act(self, episode) -> Tensor    # (B, n_taken_fs_actions, action_dim); abstract.
                                        #   Reactive agents read episode.last_obs;
                                        #   history-conditioned agents read the
                                        #   executed ground truth. Convention: never
                                        #   condition on done / metrics / logs
    def reset(self, goal) -> None       # fresh episodes; default body begins the
                                        #   adaptation's episode scope; subclasses
                                        #   raise TypeError on unsupported goals
    def adapt(self, executed, feedback) -> dict | None
                                        # what ran (done rows masked) + the env's
                                        #   response; default:
                                        #   adaptation.on_feedback(...)
    def should_stop(self) -> bool       # optional self-termination
```

`act(episode)` rather than `act(obs)`: proposed and executed actions differ
(done rows are masked), and history-conditioned policies (transformer BC,
VLA-style) need the executed ground truth at the next `act`.

Concrete agents:

- `PlannerAgent(planner: PlannerLike, n_taken_fs_actions,
  n_context_fs_actions=0, reuse_actions, adaptation)` — `act` builds the
  `Context` from the episode (seam below) and replans toward the goal,
  warm-started from the unexecuted tail of the previous plan (a memo about
  the future, private to the agent). Frozen MPC is `PlannerAgent(gd)`;
  AdaJEPA is `PlannerAgent(gd, adaptation=...)` — the experiment arm is a
  constructor argument, not a class.
- `PolicyAgent(policy, n_taken_fs_actions, adaptation)` — `act` is a forward
  pass (lands with goal-conditioned behavior cloning).

### Context and goals: the planner seam

```python
@dataclass(frozen=True)
class Context:                      # observable history, fs stride
    obs: ObsDict                    # (B, k+1, ...) frames, oldest first
    actions: Tensor                 # (B, k, action_dim) executed fs actions
                                    #   between them

class PlannerLike(Protocol):
    horizon_fs_actions: int | None
    def plan(self, context: Context, goal: Goal,
             warm_start: Tensor | None = None,   # unexecuted previous tail
             step: int | None = None) -> tuple[Tensor, np.ndarray]
```

Frames come with the actions between them because `wm.rollout` pairs each
seed frame with the action taken at it; `k = 0` is single-frame planning.
Planners accept the `Goal` variants they support (`TypeError` on the rest);
objectives dispatch on the goal type. `PlannerAgent(n_context_fs_actions=k)`
builds the context from `episode.observed`/`executed` each replan. Latent or
recurrent belief stays private to the agent, like the warm-start memo.

A planner holds the world model, the objective, and the `ActionSpaceSpec` —
nothing else. No evaluator, no env handle, no early stopping on simulator
feedback: evaluating actions in the env is the eval layer's job, once per
episode (ruled 2026-08-20 — no env evals inside planners). The legacy
`eval_every` per-optimization-step env evals leave with the native
`PlannerLike` adoption; open-loop protocols that used them for early
termination now run their full `opt_steps`.

## Adaptation (`agents/adaptation.py`)

```python
class Adaptation(Protocol):
    def begin_episode(self) -> None     # restore weights + clear buffers;
                                        #   continual learners keep state here
    def on_feedback(self, executed, feedback) -> dict | None

class NullAdaptation: ...               # both no-ops; the default
```

A strategy sees the episode's **pooled** batch feedback. Per-trajectory
adaptation (the AdaJEPA paper protocol) is a driver-level choice — batch-1
episodes per task — not a strategy feature. Strategies count their own
replans for cadence (reset in `begin_episode`).

The AdaJEPA strategy is `AdaJEPAAdaptation`: the paper's replay buffer
(`recent<N>`/`hard<N>`) and finetune cadence around `AdaJEPATrainer`, which
owns the weight-update mechanics (snapshot/restore, the shared training
`prediction_loss`). Which parameters adaptation may touch is an experiment
config choice, never a component method: `adapt.predictor_params` /
`adapt.encoder_params` name `select_params` modes (`all`, `last_block`,
`last_child`, `non_backbone`, `projector`) resolved adaptation-side —
encoders and predictors carry no TTA knowledge.
Two layers on purpose — the trainer is the reusable optimizer core, the
strategy is the protocol state: the planned continual-learning variants (a
never-reset learner, a cross-episode buffer) are new strategies over the
same trainer. Home: `agents/adajepa.py` — adaptation is an agent concern, not
planning (the module pulls `data`/`losses` into the agents package; acyclic,
and honest for a strategy that trains the model).

## The env (`envs/core.py`, `envs/vector.py`)

The env is world + task: it holds the sim, defines the task distribution, and
owns success end to end — the criterion (`eval_state`, a pure function) and
its episode-time evaluation against its own live state.

```python
class AgentEnv(Protocol):               # numpy in, numpy out
    def prepare(seed, init_state, goal=None) -> (obs, state)
                                        # the episode triple, bound atomically. goal is
                                        #   format-open: a privileged state vector today,
                                        #   an instruction/image for future task envs —
                                        #   each env accepts what it can score (TypeError
                                        #   otherwise); None = goal-free, run to budget
    def step(env_actions) -> Feedback   # INCREMENTAL: continues from the current state
    def eval_state(goal_state, cur_state) -> EvalResult   # the pure criterion
    def rollout(seed, init_state, actions)                # one-shot re-simulation
    ...                                 # task sampling, update_env — unchanged

@dataclass
class Feedback:                         # the env's response — agent-visible, so only
                                        #   agent-legitimate fields ever ride on it:
                                        #   obs channels, success, (future) rewards.
                                        #   States and infos NEVER; step strips them.
    obs: ObsDict                        # env-stride, n_taken_fs_actions*frameskip + 1
                                        #   frames incl. the acted-on frame (the env
                                        #   caches its last frame; prepare seeds it)
    success: bool | np.ndarray          # verdict vs the bound goal, checked at EVERY
                                        #   state of the block (reach-then-leave counts);
                                        #   all-False when no goal is bound
```

The driver's typed surface (`EnvLike`, in `agents/episode.py`) is `step`
alone — states, `eval_state`, and `rollout` never cross it. The eval layer
prepares the env (goal + seed + init state in one call — after goal prep,
since task sampling may park the sim elsewhere) before calling `run_episode`.

**vs. the legacy replay eval:** it re-simulated the executed prefix from the
episode start on every replan; the env now steps forward once — identical
trajectories on deterministic sims (only `snp*` corruption is
protocol-sensitive, and it is already non-reproducible) — and the eval layer
re-simulates a single time at the end (`env.rollout`) for videos and metrics,
scoring success at the same per-frame grain as `step` (one source of truth;
legacy scored block ends only, a boundary case the parity gate notes).
Plotting follows: the final comparison plot/video comes from that one rollout
through the existing evaluator path; per-replan env videos are prefix slices
of it; cost drops from O(T²) env steps per episode to O(T). One caveat:
per-replan *decoder* frames under evolving adapted weights aren't post-hoc
recoverable — a strategy can dump them in `adapt()` (it owns the wm at that
moment), opt-in. Incrementally each frame is also corrupted exactly once, so
adaptation sees the same pixels the agent saw.

## Assembly

Batched evaluation: sample tasks (`planning/tasks.py`; sources `dset`,
`random_action`, `random_state`, `file`, `segments`; objectives
`last`/`all`/`staged` — registries where a new entry is a function plus a
config), `env.prepare` once, call `run_episode` once, summarize the episode
(`final_eval/*` metrics, videos via one closing `env.rollout`). The
per-sample AdaJEPA protocol is a plain loop over batch-1 envs (`sub_env`):
fresh weights per trajectory fall out of `reset(goal)`, and reports assemble
from `BatchEpisode.logs`.

Config: the `agent` group (`agent=planner|adajepa`, later `agent=gcbc`)
composes the flat `planner` group (`planner=gd|cem`) and carries the loop
cadence (`n_taken_env_steps`; null = execute the full planned horizon) and
the adaptation block (`agent.adapt.*`); the planner group's horizon is
`horizon_env_steps` (null = `goal_H`), and the episode budget is the
plan-level `max_replans` (1 = open-loop). Per-replan reports keep their
legacy names — `mpc/success_rate` stays `mpc/` deliberately (ruled
2026-08-20): the metric describes the receding-horizon protocol, and the
name stays continuous with existing runs and dashboards. `ActionSpaceSpec`
becomes one frozen hydra node — the config-side single source of the
world-shape facts the class already owns.

## Status and migration

The migration has landed: `PlanningSession` drives `run_episode` directly
(goal-conditioned `prepare` after goal prep, one closing `env.rollout` for
plots/metrics; the per-sample paper protocol runs batch-1 episodes over
`sub_env` views), the `agent` config group composes the flat `planner` group
with the env-step keys retagged (`horizon_env_steps`, `n_taken_env_steps`,
`max_replans`), AdaJEPA's test-time adaptation is the composable
`AdaJEPAAdaptation` strategy (`agents/adajepa.py`), and `PushTAgentEnv`
composes its gymnasium sim (`.sim`) instead of inheriting it (the
`step = BaseEnvWrapper.step` MRO pin is gone; the async vectorizer's shim
adapts the wrapper back to the gymnasium surface). The MPC planner classes
are retired — MPC is the agent loop, not a planner class — and GD/CEM
implement `PlannerLike` natively (`plan(context, goal, warm_start, step)`,
`k = 0` conditioning) with the evaluator and `eval_every` removed (the
planner-seam rule above). Retirement was gated on bitwise parity with the
legacy loop — actions, `action_len`, adapted weights, per-iteration losses,
including a nonzero-action-mean masking case — on uncorrupted cells, plus a
cluster re-run of a real eval cell whose trajectory-level artifacts matched
the legacy run exactly.

Follow-ups: `k > 0` conditioning via multi-frame `wm.rollout` seeding (plus
its parity test: a `k > 0` seed must match encoding the full sequence); the
`TextGoal` objective with its scoring model; the `ActionSpaceSpec` hydra
node. Direction only: `session`/`tasks`/`evaluator`/`runner` are the
evaluation layer for agents generally, so when `PolicyAgent`/GCBC lands they
may become an `evaluation/` package, leaving `planning/` as pure optimizers.
