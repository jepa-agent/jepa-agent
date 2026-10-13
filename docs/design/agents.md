# Agent design

An **agent** is the acting entity of `jepa_agent.agents`. An episode is three
verbs — **`agent.act` → `episode.step` → `agent.adapt`** — alternated by a
stateless driver, `run_episode`: the agent decides for the episodes still
running, the episode executes those decisions in the goal-conditioned env and
records what happened, the agent learns from the transition. Planners are
optimizers an agent may use to choose actions; policies choose actions
directly; test-time adaptation is the agent's learning step. The evaluation
layer calls the driver and summarizes the episode.

```
eval layer   tasks.py (TaskSpec) ──► env.reset(seed, state_0, params) ──► run_episode(agent, env, obs_0, goal, action_spec, tasks=state_g, budget)
                                          │
agents          reset ─► [ agent.act(episode.active) ─► episode.step ─► agent.adapt ]* ─► BatchEpisode
                                                           │  scatter live episodes (others: no-op) · to_env · env.step · env.evaluate · record
                                       Env (sim state · goal · criterion inside; states reach the episode only)

planning     planners/ = flat optimizers (no loop, no env)
```

```python
def run_episode(agent, env, obs_0, goal, action_spec, *, budget) -> BatchEpisode:
    agent.reset(goal)
    episode = BatchEpisode(env, obs_0, action_spec, budget_replans=..., n_taken_fs_actions=...)
    while episode.replans_left and episode.any_active and not agent.should_stop():
        # the live episodes only — done is sticky, so the view only ever shrinks
        view = episode.active
        # plan or forward pass for those: (len(view.episode_idx), n_taken, action_dim)
        actions = agent.act(view)
        # scatter into the full block (finished episodes: env no-op) -> to_env ->
        # env.step -> env.evaluate -> record; returns the live episodes' transition record
        feedback = episode.step(actions, view.episode_idx)
        # learn from what ran and what happened
        episode.log(agent.adapt(feedback))
    return episode
```

This loop is the whole system. `act` decides for the episodes still running;
`step` executes — scattering those decisions into the lockstep batch with the
env no-op for finished episodes, converting currency, stepping the env,
scoring every state with the env's `evaluate`, counting success where the protocol's `success_check` says (the
block's end state by default, as DINO-WM judges), and recording, atomically, so stepping without recording is impossible and a
finished row can never receive a planned action; `adapt` learns from the
resulting transition. Planning cost is therefore proportional to the number
of live episodes per replan rather than `max_replans × B`
(`projects/planning_optimization/active_set_planning.md` has the benchmark).
The caller resets the env first, hands the episode its `tasks`, and supplies the budget as `max_replans`
and/or `max_env_steps` (a whole number of replans; given together, the two
must agree exactly).

## Design rules

1. **Agents are verbs; the loop is a driver.** `reset`, `act`, `adapt`,
   `should_stop` are the agent's override surface; everything semantic about
   the cadence lives in them (`n_taken_fs_actions` per replan, the adaptation
   strategy's learning schedule). The loop has no state of its own, so it is
   a module-level function — owned by neither the env nor the eval
   layer. MPC is `run_episode` driving a planner-backed agent.
2. **The episode is explicit, and it executes.** Loop state — executed
   actions, observed frames, done flags — lives in a `BatchEpisode` that is
   bound to the reset env, the `ActionSpaceSpec`, and the replan budget.
   Its `step` is the only way to advance the env, and it always records;
   `act` reads the live-row view (`episode.active`). The eval bookkeeping
   (`done`, `fs_actions_to_success`, `logs`) is off-limits to agents by
   convention — and is not in the view at all.
3. **Privilege stays behind the episode.** The env restores the world
   (`reset`), advances it (`step` returns frames and states), and judges one
   state under one task (`evaluate(state, task)`, pure). The episode holds the
   tasks and is the seam: it scores every state of a block with `evaluate`,
   counts success under its `success_check`, and hands the agent only frames
   and the per-env-step `success` verdicts as evaluated. States and
   tasks never reach the agent; metrics are recorded in the episode's ledger.
4. **Goals are format-open, at both seams.** Agent-side, `Goal` variants
   are frozen dataclasses (`ObsGoal`, `TextGoal`, ...) and an agent raises
   `TypeError` on formats it doesn't accept; `Goal.select(episode_idx)`
   yields the goal for the episodes in view (batched formats index
   themselves, batch-free ones are shared). Env-side, the task is a value the
   episode passes to `evaluate`: a privileged goal state here, `None` for an
   env whose task lives in the world, an instruction or image later.

## Time scales

One **frameskip action** (fs action) = `frameskip` consecutive **env steps**,
flattened into one normalized vector: the model's atomic step vs. the
simulator's raw tick (the env actions are distinct — this differs from
action repeat). A **replan** is the decision event between executed blocks:
the planner imagines `horizon_fs_actions` ahead and the agent executes the
first `n_taken_fs_actions` — receding-horizon MPC's prediction horizon vs.
applied moves.

- `*_fs_actions` names count fs actions (`n_taken_fs_actions`,
  `horizon_fs_actions`, `fs_actions_to_success`); `*_env_steps` names count
  env steps (`max_env_steps`, `n_taken_env_steps`, `horizon_env_steps`).
  Tensors keep plain names (`actions`, `executed`) and are always fs
  actions; bare `frameskip` is the integer ratio. Conversions divide exactly
  or raise.
- Two currencies: the model side speaks normalized fs actions, the env raw
  env actions. `ActionSpaceSpec` (`jepa_agent/agents/action_space.py`) is
  the single converter, applied inside `BatchEpisode.step`:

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
    def to_fs_count(n_env_steps)    # exact divide or raise
```

(Finished episodes get `fs_noop` by construction — `BatchEpisode.step`
scatters only the live episodes' actions — so there is no separate masking helper.)

## The episode (`agents/episode.py`)

```python
class SuccessCheck(StrEnum):            # where in an executed block success counts
    BLOCK_END = "block_end"             #   the state the block ends in (DINO-WM; default)
    EVERY_ENV_STEP = "every_env_step"   #   any env step of the block (first crossing, exact reach step)

class BatchEpisode:                     # the episode in progress: env + action_spec + budget + ledger
    env, action_spec, tasks                    # the reset env, the currency converter, one task per episode
    success_check: SuccessCheck         # the protocol's notion of reached (a plan-config key)
    budget_replans, budget_fs_actions, budget_env_steps
    actions: Tensor                     # (B, budget_fs_actions, action_dim),
                                        #   preallocated, cursor-written per replan —
                                        #   cadence-agnostic: step() appends whatever
                                        #   block length actually ran
    obs: ObsDict                        # (B, budget_fs_actions + 1, ...) per key,
                                        #   preallocated; frame t = the observation
                                        #   after t executed fs actions (frame 0 = obs_0)
    frames: ObsDict | None              # (B, budget_env_steps + 1, ...) every simulator
                                        #   frame, kept only with keep_env_stride_frames
                                        #   (videos, latent dumps)
    metrics: dict[str, ndarray]         # (B, budget_env_steps) per metric the env's
                                        #   evaluate reports, one value per env step
    executed: Tensor                    # (B, num_fs_actions, action_dim) view
    observed: ObsDict                   # (B, num_fs_actions + 1, ...) view — what
                                        #   history-conditioned agents read
    last_obs: ObsDict                   # (B, 1, ...) view: the latest frame
    env_frames: ObsDict                 # (B, num_env_steps + 1, ...) view of frames
    done: np.ndarray                    # (B,) STICKY success — the episode ORs the
                                        #   verdicts success_check counts
    fs_actions_to_success: np.ndarray   # (B,) fs actions until first success, attributed
                                        #   to the reach block's end (np.inf if never)
    env_steps_to_success: np.ndarray    # (B,) the exact first-reach env step —
                                        #   plots stop here (a block end under BLOCK_END)
    num_replans, num_fs_actions, num_env_steps
    logs: list[dict]                    # one dict per replan (incl. t_act_s, n_active)
    replans_left, any_active: bool      # budget left / some episode not done
    batch_size: int; episode_idx: ndarray   # B, and arange(B) — the full-batch view
    active: EpisodeView                 # the live episodes: same read surface, where(~done)
    def step(self, actions, episode_idx=None) -> Feedback
                                        # THE execution verb for (n, k, d) actions
                                        #   (default: the live episodes): scatter into a full
                                        #   block, other rows = fs_noop -> to_env -> env.step
                                        #   -> env.evaluate -> record (obs subsampled
                                        #   [::frameskip], metrics, done |= success);
                                        #   returns the live episodes' transition record
    def log(self, entry) -> None        # per-replan metrics, stamped with the replan index

class EpisodeView:                      # what act() receives: the read surface over the live episodes
    episode_idx: ndarray                # (B_live,) indices into the full batch
    batch_size                          # the FULL batch (per-episode agent state sizes by it)
    action_spec, num_fs_actions, executed, observed, last_obs   # restricted to episode_idx
```

- Everything model-facing in the episode is data the agent produced or
  already saw; its eval bookkeeping (`done`, `fs_actions_to_success`,
  `logs`) is off-limits to agents by convention (the view an agent receives
  simply omits finished episodes, so `done` is not even inferable from it).
- Obs are retained at the fs stride (`step` subsamples the env-stride
  response); env-stride history is transient in `Feedback.obs` unless the
  episode was built with `keep_env_stride_frames` (the session does this
  when it will write videos or latent dumps).
- Batches run in lockstep: finished episodes keep executing the env no-op —
  never planned for, since `step` scatters only the live episodes' actions — and
  a block always executes in full. `success_check` says where in it success
  counts: `block_end` (default) judges the state the executed actions end
  in — the DINO-WM protocol, under which a mid-block crossing the block
  leaves again is not a success — and `every_env_step` counts the first
  crossing. Success is sticky in the episode either way; metrics attribute
  it to the reach block's end (`fs_actions_to_success`, comparable across
  protocols) while plots and videos stop at the counted reach step
  (`env_steps_to_success`), so post-success drift appears in no number and
  no frame. A reach-*and-stay* notion of success would be a new `evaluate`
  criterion; the loop stays the same.
- Planning a shrinking batch changes nothing semantically but is not
  bitwise-identical to planning the full batch: GPU kernels pick algorithms
  by shape, so a row planned among 50 and among 6 can differ at float-noise
  level, which 100 GD steps may amplify into a different, equally valid
  plan. Per-sample protocols (B = 1) are unaffected.

## The agent (`agents/base.py`, `agents/planning_agent.py`)

```python
class BaseAgent(ABC):
    n_taken_fs_actions: int             # frameskip actions executed PER REPLAN
    adaptation: Adaptation              # NullAdaptation when not learning

    def act(self, episode) -> Tensor    # (len(episode.episode_idx), n_taken_fs_actions, action_dim);
                                        #   abstract. The driver passes episode.active, so
                                        #   finished episodes are never planned for; per-episode
                                        #   agent state (a warm-start memo) indexes by
                                        #   episode.episode_idx. Reactive agents read last_obs;
                                        #   history-conditioned agents the executed ground
                                        #   truth. Eval bookkeeping is not in view
    def reset(self, goal: Goal | None) -> None   # fresh episodes (None: the agent needs no target); default body begins the
                                        #   adaptation's episode scope; subclasses
                                        #   raise TypeError on unsupported goals
    def adapt(self, feedback) -> dict | None
                                        # the live episodes' transition record: what ran +
                                        #   the env's response; default:
                                        #   adaptation.on_feedback(feedback)
    def should_stop(self) -> bool       # optional self-termination
```

`act` takes the episode view rather than an observation because
history-conditioned policies (transformer BC, VLA-style) need the executed
ground truth at the next `act`, and because the episodes in view change as
episodes finish — an agent with per-episode state (a planner's warm-start
memo) indexes it by `episode.episode_idx`, sizing it by `episode.batch_size`.

### Concrete agents

- `PlannerAgent(planner: BasePlanner, n_taken_fs_actions,
  n_context_fs_actions=0, reuse_actions, adaptation)` — `act` builds the
  `Context` from the view (seam below) and replans toward
  `goal.select(episode_idx)`, warm-started from the unexecuted tail of the
  previous plan — a memo about the future, private to the agent, kept for
  the full batch and indexed by the episodes in view (replan 0 sees every
  episode and done is sticky, so a live episode always has an entry). Frozen MPC is
  `PlannerAgent(gd)`; AdaJEPA is `PlannerAgent(gd, adaptation=...)` — the
  experiment arm is a constructor argument.
- `PolicyAgent(policy, n_taken_fs_actions, adaptation)` — `act` is a forward
  pass (lands with goal-conditioned behavior cloning).

### Context and goals: the planner seam

```python
@dataclass(frozen=True)
class Context:                      # observable history, fs stride
    obs: ObsDict                    # (B, k+1, ...) frames, oldest first
    actions: Tensor                 # (B, k, action_dim) executed fs actions
                                    #   between them

class BasePlanner(ABC):              # planning/planners/base.py: the flat optimizers' base
    horizon_fs_actions: int | None
    def plan(self, context: Context, goal: Goal,
             warm_start: Tensor | None = None,   # unexecuted previous tail
             step: int | None = None) -> tuple[Tensor, np.ndarray]
```

Frames come with the actions between them because `wm.rollout` pairs each
seed frame with the action taken at it; `k = 0` is single-frame planning.
Planners accept the `Goal` variants they support (`TypeError` on the rest);
objectives dispatch on the goal type. `PlannerAgent(n_context_fs_actions=k)`
builds the context from the view's `observed`/`executed` each replan. Latent
or recurrent belief stays private to the agent, like the warm-start memo.

A planner holds the world model, the objective, and the `ActionSpaceSpec`,
and runs its full `opt_steps` blind to the simulator; the eval layer
evaluates the chosen actions in the env, once per episode.

## Adaptation (`agents/adaptation.py`)

```python
class Adaptation(ABC):
    def begin_episode(self) -> None     # restore weights + clear buffers;
                                        #   continual learners keep state here
    def on_feedback(self, feedback) -> dict | None

class NullAdaptation(Adaptation): ...   # both no-ops: "no adaptation", spelled out; the default
```

- A strategy sees the **live episodes'** transition, pooled across them
  (finished episodes produce no transition, so nothing ever trains on a parked episode's
  no-op steps); per-trajectory adaptation (the AdaJEPA paper protocol) is a
  driver-level choice — batch-1 episodes per task.
- Strategies count their own replans for cadence (reset in
  `begin_episode`).
- The AdaJEPA strategy (`agents/adajepa.py`) is `AdaJEPAAdaptation`: the
  paper's replay buffer (`recent<N>`/`hard<N>`) and finetune cadence around
  `AdaJEPATrainer`, which owns the weight-update mechanics (snapshot/restore,
  the shared training `prediction_mse`). Which parameters adaptation may
  touch is an experiment config choice: `adapt.predictor_params` /
  `adapt.encoder_params` name `select_params` modes (`all`, `last_block`,
  `last_child`, `non_backbone`, `projector`), resolved adaptation-side.
  Trainer and strategy stay two layers because the continual-learning
  variants (a never-reset learner, a cross-episode buffer) are new
  strategies over the same trainer.

## The env (`envs/core.py`, `envs/vector.py`)

The env is world + task (design: [envs.md](envs.md)). It binds the goal and
restores the world, advances the sim, and judges a state; it never sees the
agent and never builds a `Feedback`.

```python
class AgentEnv(ABC):                    # numpy in, numpy out; remembers nothing about an episode
    def reset(seed, state, **knobs) -> (obs, state)   # restore the world under this
                                        #   episode's params (keyword-only, per env)
    def step(actions) -> (obses, states)              # INCREMENTAL: T frames, T states
    def evaluate(state, task) -> EvalResult           # the pure criterion: state + task
                                        #   in, verdict out; TypeError on a missing task
    def sample_random_start_state(seed, **knobs), sample_random_goal_state(seed, start_state, **knobs)   # opt-in
    def close()

@dataclass
class Feedback:                         # one executed block as a transition record, built
                                        #   by episode.step: frames, verdicts, the actions
                                        #   that ran, and the episodes they cover. Agent-
                                        #   visible, so only agent-legitimate fields ride on
                                        #   it — states, rewards (the JEPA models are
                                        #   reward-free; docs/tbd.md), and infos NEVER.
    obs: ObsDict                        # env-stride, n_taken_fs_actions*frameskip + 1
                                        #   frames incl. the acted-on frame (the episode's
                                        #   own last_obs, prepended)
    success: np.ndarray                 # (n, T) per-env-step verdicts from env.evaluate, as
                                        #   evaluated; what counts as a reach is the episode's
                                        #   success_check, not the agent's business
    executed: Tensor                    # (n, T_fs, action_dim) what ran, model currency
    episode_idx: ndarray                # (n,) which episodes of the batch this record covers
```

- The episode types its env as `VectorAgentEnv` and calls two things on it:
  `step` and `evaluate(states, tasks)`, with the tasks it was given. The env steps forward once per replan, always for the
  full batch (finished episodes execute the no-op, so the ledger stays
  rectangular). Nothing is re-executed afterwards: metrics, videos, and latent
  dumps are read from the ledger (`planning/report.py`), so they describe the
  trajectory that produced the success flags — O(T) env steps per episode.
- Plotting: the final comparison plot/video pairs the kept simulator frames
  with the decoder's view of the model's imagined rollout of the executed
  actions. One caveat: per-replan *decoder* frames under evolving adapted
  weights aren't post-hoc recoverable — a strategy that needs them can dump
  them in `adapt()`, where it owns the model.
- Corruption: each frame is rendered (and corrupted) exactly once, so
  adaptation sees the same pixels the agent saw.

### Construction: one sampling, one reset

```python
# eval layer (session): tasks.py samples the tasks, then defines the episode
tasks = prepare_task_spec(task_source, ctx)  # TaskSpec: state_0, params, state_g, goal
obs_0, _ = env.reset(eval_seed, tasks.state_0, tasks.params)
# the episode — AFTER task prep (task sampling may park the sim elsewhere)
episode = run_episode(
    agent,
    env,
    obs_0,
    tasks.goal,
    action_spec,
    tasks=tasks.state_g,
    max_replans=max_replans,
)  # eval budget (paper: 20) —
#   may exceed goal_H env steps
```

## Assembly

- Batched evaluation: sample tasks (`planning/tasks.py`; sources `dset` /
  `dset_final` / `random_action` / `random_state` / `file` / `segments`,
  objectives `last`/`all`/`staged` — registries, a new entry = a function + a config),
  `env.reset` once, call `run_episode` once with the tasks, summarize
  from the ledger (`final_eval/*` metrics, videos; `planning/report.py`).
- Per-sample AdaJEPA protocol: a plain loop over batch-1 envs (`sub_env`) —
  fresh weights per trajectory fall out of `reset(goal)`; reports assemble
  from `BatchEpisode.logs`, under the `mpc/` metric prefix (the metric
  describes the receding-horizon protocol).
- Config: the `agent` group (`agent=planner|adajepa`, later `gcbc`) composes
  the flat `planner` group (`gd|cem`) and carries the loop cadence
  (`n_taken_env_steps`; null = execute the full planned horizon) and the
  adaptation block (`agent.adapt.*`); the planner's horizon is
  `horizon_env_steps` (null = `goal_H`), and the episode budget is the
  plan-level `max_replans` (1 = open-loop).

The top-level plan keys `raw_action_low` / `raw_action_high` optionally bound
planner proposals. Set both to finite vectors of length `env_action_dim` in
**raw env-action units**, with low strictly below high in every dimension.
They default to `null`, preserving reference parity; dataset `action_low` /
`action_high` attributes are never used implicitly. Bounds are normalized once
with the dataset mean/std and repeated across frameskip, then applied to CEM
candidates/means, GD initialization/updates/noise, and MPPI samples/policy
actions (including its internal action scale). Construction logs the raw and
model boxes, or the unbounded protocol. See [TBD #2](../tbd.md#2-planners-default-to-unbounded-actions-planningplannersgdpy-cempy).

## Status and follow-ups

Everything above is implemented. `PlanningSession` is the evaluation layer,
`PlannerAgent` over GD/CEM is the production path, and the AdaJEPA paper
protocol is `agent=adajepa`. Planners condition on a single frame today
(`k = 0`).

- Planning on `k > 0` context — the multi-frame `wm.rollout` path, with a
  parity test (a `k > 0` seed must match encoding the full sequence). The
  `TextGoal` objective lands with its scoring model.
- `ActionSpaceSpec` hydra node — the config-side single source of the
  world-shape facts the class already owns.
- Checkpoint `kind` — a `MODEL_BUILDERS` registry and generic `load_model()`
  so policy checkpoints load through the same module (format v1 unchanged;
  absent `kind` → world model).
- `PolicyAgent` + goal-conditioned BC — the first non-planner agent; with
  it, `session`/`tasks`/`report`/`runner` may become an `evaluation/`
  package, leaving `planning/` as pure optimizers.
