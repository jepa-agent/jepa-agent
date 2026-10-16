# Agent design

An agent in `jepa_agent.agents` chooses actions and learns from their results.
A stateless driver, `run_episode`, alternates three calls,
**`agent.act` → `episode.step` → `agent.adapt`**. `agent.act` chooses actions
for the episodes still running. `episode.step` executes them in the env and
records what happened, and `agent.adapt` learns from that transition.

Planners are optimizers an agent may use to choose actions, and policies
choose actions directly. Test-time adaptation is the agent's learning step.
The evaluation layer calls the driver and summarizes the episode.

```
eval layer   tasks.py (TaskSpec) ──► env.reset(seed, state_0, params) ──► run_episode(agent, env, obs_0, goal, action_spec, tasks=state_g, budget)
                                          │
agents          reset ─► [ agent.act(episode.active) ─► episode.step ─► agent.adapt ]* ─► BatchEpisode
                                                           │  scatter live episodes (others: no-op) · to_env · env.step · env.evaluate · record
                                       Env (sim state · goal · criterion inside; states reach the episode only)

planning     planners/ = flat optimizers (no loop, no env)
```

## Episode loop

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

This loop is the whole system. `episode.step` is one atomic call that scatters
the agent's actions into the lockstep batch, gives finished episodes the env
no-op, converts the actions to env currency and steps the env. It then scores
every state with the env's `evaluate`, counts success where the protocol's
`success_check` says and records the result. By default success counts at the
block's end state, as DINO-WM judges it.

Because the call is atomic, the env cannot step without the episode recording
it, and a finished episode never receives a planned action. Planning cost
therefore grows with the number of live episodes per replan rather than with
`max_replans × B`, as the benchmark in
`projects/planning_optimization/active_set_planning.md` shows.

The caller resets the env first and hands the episode its `tasks`. It sets the
budget with `max_replans`, `max_env_steps` or both. The budget is a whole
number of replans, and when both keys are given they must agree exactly.

## Design rules

### Agent and episode

1. **Verbs and driver.** Agents are verbs, and the loop is a driver. `reset`,
   `act`, `adapt` and `should_stop` are the agent's override surface, and
   everything semantic about the cadence lives in them. That includes
   `n_taken_fs_actions` per replan and the adaptation strategy's learning
   schedule. The loop has no state of its own, so it is a module-level
   function that neither the env nor the eval layer owns. MPC is
   `run_episode` driving a planner-backed agent.
2. **Explicit episode.** The episode is an explicit object that executes.
   Executed actions, observed frames and done flags live in a `BatchEpisode`
   bound to the reset env, the `ActionSpaceSpec` and the replan budget. Its
   `step` is the only way to advance the env, and it always records. `act`
   reads the live-row view, `episode.active`. By convention agents do not
   touch the eval bookkeeping (`done`, `fs_actions_to_success`, `logs`), and
   the view does not contain it.

### State and goals

3. **Privileged state.** Privileged state stays behind the episode. The env
   restores the world with `reset`, advances it with `step`, which returns
   frames and states, and judges one state under one task with the pure
   `evaluate(state, task)`. The episode holds the tasks and scores every state of a
   block with `evaluate`. It counts success under its `success_check` and
   hands the agent only frames and the per-env-step `success` verdicts as
   evaluated. States and tasks never reach the agent, and metrics stay in the
   episode's ledger.
4. **Goal formats.** Goals are format-open on both sides. On the agent side,
   `Goal` variants are frozen dataclasses (`ObsGoal`, `TextGoal`, ...), and an
   agent raises `TypeError` on a format it does not accept.
   `Goal.select(episode_idx)` yields the goal for the episodes in view.
   Batched formats index themselves, and batch-free ones are shared. On the
   env side, the task is a value the episode passes to `evaluate`. It is a
   privileged goal state, or `None` for an env whose task lives in the world.

## Time scales

One **frameskip action** (fs action) is `frameskip` consecutive **env steps**,
flattened into one normalized vector. It is the model's atomic step, and the
env step is the simulator's raw tick. The env actions inside one fs action are
distinct, which is how it differs from action repeat. A **replan** is the
decision event between executed blocks. The planner imagines
`horizon_fs_actions` ahead and the agent executes the first
`n_taken_fs_actions`, like the prediction horizon and the applied moves of
receding-horizon MPC.

- **Names.** `*_fs_actions` names count fs actions (`n_taken_fs_actions`,
  `horizon_fs_actions`, `fs_actions_to_success`), and `*_env_steps` names
  count env steps (`max_env_steps`, `n_taken_env_steps`, `horizon_env_steps`).
  Tensors keep plain names (`actions`, `executed`) and always hold fs actions.
  Bare `frameskip` is the integer ratio, and conversions divide exactly or
  raise.
- **Currencies.** The model side speaks normalized fs actions, and the env
  speaks raw env actions. `ActionSpaceSpec`
  (`jepa_agent/agents/action_space.py`) is the single converter, applied
  inside `BatchEpisode.step`.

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

Finished episodes get `fs_noop` by construction, because `BatchEpisode.step`
scatters only the live episodes' actions, so no separate masking helper
exists.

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

- **Agent view.** Everything model-facing in the episode is data the agent
  produced or already saw. The view an agent receives omits finished episodes
  and carries no `done` flag.
- **Frame stride.** Observations are kept at the fs stride, because `step`
  subsamples the env-stride response. Env-stride history lasts only for one
  `Feedback.obs` unless the episode was built with `keep_env_stride_frames`.
  The session sets that flag when it will write videos or latent dumps.
- **Lockstep batches.** Batches run in lockstep, so finished episodes keep
  executing the env no-op. They are never planned for, since `step` scatters
  only the live episodes' actions, and a block always executes in full.
- **Success counting.** `success_check` says where in a block success counts.
  `block_end` (default) judges the state the executed actions end in. This is
  the DINO-WM protocol, under which a mid-block crossing that the block leaves
  again is not a success. `every_env_step` counts the first crossing, and
  either way success is sticky in the episode.
- **Reach step.** Metrics attribute success to the end of the reach block
  (`fs_actions_to_success`), which is comparable across protocols. Plots and
  videos stop at the counted reach step (`env_steps_to_success`). Under
  `every_env_step`, metrics read at the end of the reach block can include
  drift after the first success inside that block. Success that requires
  reaching *and staying* would be a new `evaluate` criterion, with the same
  loop.
- **Shrinking batches.** Planning a shrinking batch changes nothing
  semantically, but it is not bitwise-identical to planning the full batch.
  GPU kernels pick algorithms by shape, so a row planned among 50 and among 6
  can differ at float-noise level. Over 100 GD steps that difference may grow
  into a different, equally valid plan. Per-sample protocols (B = 1) are
  unaffected.

## Agents (`agents/base.py`, `agents/planning_agent.py`)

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

`act` takes the episode view rather than an observation for two reasons.
History-conditioned policies, such as transformer BC or VLA-style policies,
need the executed ground truth at the next `act`. The episodes in view also
change as episodes finish. An agent with per-episode state, such as a
planner's warm-start memo, indexes that state by `episode.episode_idx` and
sizes it by `episode.batch_size`.

### Planner agent

`PlannerAgent(planner: BasePlanner, n_taken_fs_actions,
n_context_fs_actions=0, reuse_actions, adaptation)` is the concrete agent. Its
`act` builds the `Context` from the view and replans toward
`goal.select(episode_idx)`. With `reuse_actions` set, each replan is
warm-started from the unexecuted tail of the previous plan. The agent keeps that tail private, for the full
batch, and indexes it by the episodes in view. Replan 0 sees every episode and
done is sticky, so a live episode always has an entry.

Frozen MPC is `PlannerAgent(gd)`, and AdaJEPA is
`PlannerAgent(gd, adaptation=...)`, so the experiment arm is a constructor
argument. `PlannerAgent` over GD or CEM is the production path.

### Planner context and goals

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
seed frame with the action taken at it. `k = 0` is single-frame planning, and
planners condition on a single frame. `PlannerAgent(n_context_fs_actions=k)`
builds the context from the view's `observed` and `executed` at each replan.
Latent or recurrent belief stays private to the agent, like the warm-start
memo.

Planners accept the `Goal` variants they support and raise `TypeError` on the
rest, and objectives dispatch on the goal type. A planner holds the world model,
the objective and the `ActionSpaceSpec`. It runs its full `opt_steps` without
access to the simulator, and the eval layer evaluates the chosen actions in
the env once per episode.

## Adaptation (`agents/adaptation.py`)

```python
class Adaptation(ABC):
    def begin_episode(self) -> None     # restore weights + clear buffers;
                                        #   continual learners keep state here
    def on_feedback(self, feedback) -> dict | None

class NullAdaptation(Adaptation): ...   # both no-ops: "no adaptation", spelled out; the default
```

- **Live transitions.** A strategy sees the **live episodes'** transition,
  pooled across them. Finished episodes produce no transition, so nothing
  trains on the no-op steps of a finished episode. Per-trajectory adaptation,
  the AdaJEPA paper protocol, is a driver-level choice of batch-1 episodes per
  task.
- **Cadence.** Strategies count their own replans for cadence and reset the
  count in `begin_episode`.
- **AdaJEPA strategy.** The AdaJEPA strategy (`agents/adajepa.py`) is
  `AdaJEPAAdaptation`. It wraps the paper's replay buffer
  (`recent<N>`/`hard<N>`) and finetune cadence around `AdaJEPATrainer`. The
  trainer owns the weight updates, including snapshot and restore and the
  shared training `prediction_mse`.
- **Parameter selection.** The experiment config chooses the parameters
  adaptation may touch. `adapt.predictor_params` and `adapt.encoder_params`
  name `select_params` modes (`all`, `last_block`, `last_child`,
  `non_backbone`, `projector`), resolved on the adaptation side.
- **Trainer and strategy.** Trainer and strategy are separate layers. A
  continual-learning variant, such as a learner that is never reset or a
  buffer that spans episodes, is a new strategy over the same trainer.

## Env boundary (`envs/core.py`, `envs/vector.py`)

The env is a world plus a task, as [envs.md](envs.md) describes. It restores
the world, advances the sim and judges a state against the task the episode
passes in. It never sees the agent and never builds a `Feedback`.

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

- **Env calls.** The episode types its env as `VectorAgentEnv` and calls two
  methods on it, `step` and `evaluate(states, tasks)` with the tasks it was
  given. The env steps once per replan, always for the full batch. Finished
  episodes execute the no-op, so the ledger stays rectangular.
- **No re-execution.** Nothing is re-executed afterwards. Metrics, videos and
  latent dumps are read from the ledger (`planning/report.py`), so they
  describe the trajectory that produced the success flags, and an episode
  costs only O(T) env steps.
- **Plots.** The final comparison plot or video pairs the kept simulator
  frames with the decoder's view of the model's imagined rollout of the
  executed actions. Per-replan *decoder* frames under changing adapted weights
  cannot be recovered afterwards. A strategy that needs them can save them in
  `adapt()`, where it owns the model.
- **Corruption.** Each frame is rendered and corrupted exactly once, so
  adaptation sees the same pixels the agent saw.

## Evaluation layer

`PlanningSession` is the evaluation layer, which samples the tasks once,
resets the env once and runs the episode.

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

- **Batched evaluation.** The session samples tasks with `planning/tasks.py`,
  resets the env, calls `run_episode` once with the tasks and summarizes from
  the ledger (`final_eval/*` metrics and videos, `planning/report.py`). The
  task sources are `dset`, `dset_final`, `random_action`, `random_state`,
  `file` and `segments`, and the objectives are `last`, `all` and `staged`. Both
  are registries, where a new entry is a function plus a config.
- **Per-sample protocol.** The AdaJEPA paper protocol, `agent=adajepa`, runs
  per sample as a plain loop over batch-1 envs (`sub_env`). Fresh weights per
  trajectory follow from `reset(goal)`. Reports assemble from
  `BatchEpisode.logs` under the `mpc/` metric prefix, which names the
  receding-horizon protocol.

### Configuration

The `agent` group (`agent=planner|adajepa`) composes the flat `planner` group
(`gd|cem|mppi`). It carries the loop cadence in `n_taken_env_steps`, where
null executes the full planned horizon, and the adaptation block
`agent.adapt.*`. The planner's horizon is `horizon_env_steps`, where null
means `goal_H`. The episode budget is the plan-level `max_replans`, and 1 is
open-loop.

### Action bounds

The top-level plan keys `raw_action_low` / `raw_action_high` optionally bound
planner proposals. Set both to finite vectors of length `env_action_dim` in
**raw env-action units**, with low strictly below high in every dimension.
They default to `null`, which preserves reference parity, and the dataset's
`action_low` / `action_high` attributes are never used implicitly.

Bounds are normalized once with the dataset mean and std and repeated across
frameskip. They apply to CEM candidates and means, to GD initialization,
updates and noise, and to MPPI samples and policy actions, including MPPI's
internal action scale. Construction logs the raw and model boxes, or the
unbounded protocol. [TBD #2](../tbd.md#2-planners-default-to-unbounded-actions-planningplannersgdpy-cempy)
records the unbounded default.
