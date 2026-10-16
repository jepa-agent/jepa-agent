# Environment API design

Every environment in `jepa_agent.envs` sits behind one small contract, which
the episode driver, the goal sources and the reports all use. The env owns the
world and judges success, and the episode owns the task and the record of what
happened. Batched execution uses a matching vector contract, and sensor
corruption is applied at the env boundary.

## Composition

An env is a world plus a way to judge a state under a task. It remembers
nothing about an episode. Resetting the world and choosing the task are
separate steps, and the episode holds the tasks for its whole run. Inside the
episode, `env.evaluate(states, tasks)` is the only place where a task and a
live state meet.

The episode is also the only thing that builds a `Feedback`, and the only
record of what happened. Nothing is ever re-executed. The vector contract has
three implementations, `SyncVectorAgentEnv`, `AsyncVectorAgentEnv` and the
rope's `RopeVectorAgentEnv`.

```
 dataset[i] ─► (obs, act, state, params)     task source ─► TaskSpec(state_0, params, state_g, goal)
                                                                 │
 session   env.reset(seeds, state_0, params)
           run_episode(agent, env, obs_0, goal, action_spec, tasks=state_g)           ▼
           ┌────────────────── BatchEpisode.step — the seam ────────────────────────────┐
           │ agent.act(view) ─► actions ─► action_spec.to_env ─► env.step ─► obses (B,T,…), states (B,T,S)
           │                                       env.evaluate(states, tasks) ─► success, metrics (B,T)
           │ Feedback(obs=[last_obs | obses], success) ─► agent.adapt        states stay in here
           └────────────────────────────────────────────────────────────────────────────┘
 report    summarize(episode) ─► success_rate, metrics;  save_video(episode, obs_g, wm)   (reads the ledger)
```

```python
# envs/core.py — numpy only; torch never crosses
ObsDict = dict[str, np.ndarray]                # keys are the env's (e.g. "visual", "proprio")

@dataclass(frozen=True)
class EvalResult:  success: bool; metrics: dict[str, float]

@dataclass
class Feedback:                                # the agent's transition record; built by the episode, never by an env
    obs: ObsDict                               # (n, T+1, ...) env stride, the acted-on frame in front
    success: np.ndarray                        # (n, T) one verdict per env step
    executed: Tensor                           # (n, T_fs, A_fs) frameskip actions that ran (torch, typed Any here)
    episode_idx: np.ndarray                    # (n,) which of the batch's B episodes each entry is

class AgentEnv(ABC):                           # one env = world + task; every wrapper implements it directly
    def reset(self, seed: int, state: (S,)) -> (ObsDict, (S,))   # world: restore; per-episode knobs are keyword-only args, reverting to the constructor value when left out
    def step(self, actions: (T, A)) -> (ObsDict, (T, S))         # advance the live sim; T frames, T states
    def evaluate(self, state: (S,), task) -> EvalResult          # the criterion, pure and sim-free: state + task in, verdict out; nothing remembered
    def measure(self, state: (*, S), task) -> dict[str, (*)]     # opt-in: named measures in the env's units; "goal_distance" required, the rest the env's own; may read the episode's knobs as reset left them; may cost more than evaluate
    def sample_random_start_state(self, seed, **knobs) -> (S,)           # opt-in: a random start under the episode's reset knobs; raises where there is no start distribution
    def sample_random_goal_state(self, seed, start_state: (S,), **knobs) -> (S,)   # opt-in: a random goal for that start (tasks may couple the two)
    def close(self) -> None                                      # default: no-op

def stack_obs_dicts(dcts) -> ObsDict
```

```python
# concrete — every knob is a constructor kwarg, listed in the env's config group; per-episode ones repeat on reset
#                                                                                             reset params
PushTAgentEnv(with_velocity, with_target, render_size, shape, color, agent_color, goal_color)   shape, color, agent_color, goal_color
PointMazeAgentEnv(maze, reward_type, reset_target, with_target, render_size, density_scale, damping_scale)   —
TwoRoomAgentEnv(render_size, img_size, wall_location, door_location, device)                    wall_location, door_location
ManiSkillAgentEnv(task, image_size, action_repeat, max_episode_steps)                           —
OGBenchAgentEnv(task, image_size, action_repeat, max_episode_steps)                             —
RopeAgentEnv(image_size, device, rope_model, settle_frames_on_reset, start_settle_frames, ...)   —
# all six judge success against the task the episode passes in; ManiSkill and OGBench keep their task objects
# (make_env, build_state, restore, eval, goal_from_init; OGBench also read_proprio, render)
# RopeAgentEnv is `newton_rope` (envs/newton/rope): no per-episode params -- rope_model is a
# construction knob, not a reset one. RopeVectorAgentEnv puts N envs in one Newton model as N worlds.
```

```python
# envs/registration.py
register_env(name, factory)
make_env(name, corruption: str | None = None, **kwargs) -> AgentEnv    # factory(**kwargs); CorruptionWrapper when asked

# envs/corruption.py
CorruptionWrapper(env: AgentEnv, corruption, level=None, seed=None)    # an AgentEnv over an AgentEnv
    reset, step:                              corrupt the "visual" frames
    evaluate, measure, sample_*, close:       delegate
```

```python
# envs/vector.py — leading axis = env index; no gymnasium
class VectorAgentEnv(ABC):
    num_envs: int
    def reset(self, seeds, states: (B, S), params: Sequence[Mapping] | None = None) -> (ObsDict, (B, S))
    def step(self, actions: (B, T, A)) -> (ObsDict (B, T, ...), (B, T, S))
    def evaluate(self, states: (B, *, S), tasks) -> dict[str, np.ndarray]   # one task per member -> {"success": (B, *), <metric>: (B, *)}
    def measure(self, states: (B, *, S), tasks) -> dict[str, np.ndarray]    # one task per member -> {<measure>: (B, *)}; raises when the members have none
    def sample_random_start_state(self, seeds, params=None) -> (B, S)                     # each member samples under its own params
    def sample_random_goal_state(self, seeds, start_states: (B, S), params=None) -> (B, S)
    def sub_env(self, index: int) -> AgentEnv                            # one member env, for per-sample protocols
    def close(self) -> None

SyncVectorAgentEnv(env_fns)      # in-process loop

# envs/vector_async.py — the one vector module that imports gymnasium
AsyncVectorAgentEnv(env_fns)     # gymnasium AsyncVectorEnv; the worker shim slices its own row for each *_batched call
```

```python
# agents/episode.py — the seam and the record (docs/design/agents.md)
class BatchEpisode:
    def __init__(self, env: VectorAgentEnv, obs_0, action_spec, *, tasks, budget_replans, n_taken_fs_actions,
                 keep_env_stride_frames=False, success_check=SuccessCheck.BLOCK_END)   # tasks: one per episode, held here, never shown to the agent
    def step(self, actions: (n, k, A_fs), episode_idx=None) -> Feedback:
        full = scatter into (B, k, A_fs); finished episodes get the no-op
        obses, states = self.env.step(self.action_spec.to_env(full))
        verdicts = self.env.evaluate(states, self.tasks)                 # the one place a task and a live state meet
        record actions, frames (fs stride; env stride if kept), metrics, sticky done (success counted where
                                                                 success_check says: the block end, or any env step), reach step
        return Feedback(obs=prepend(last_obs, obses)[idx], success[idx], executed=actions, episode_idx=idx)

# planning (planning/tasks.py)
TaskSpec(env_name, state_0, params, state_g | None, goal: Goal | None, goal_H, gt_actions)   # B tasks, every field checked against B; state_g is what the env judges against, goal what the agent is shown
  save(path) / load(path, env_name)                                        # task_spec.npz — arrays + JSON meta, no pickle; another env's spec is refused
data:      dset[i] -> (obs, act, state, params)                            # the fourth element is the env's reset params
task sources (TASK_SOURCES; a new suite = one new entry)
  replay (dset, random_action, segments):  env.reset(seeds, state_0, params); obses, states = env.step(actions); state_g = the last state, goal = ObsGoal(the last frame)
  random_state:  state_0 = env.sample_random_start_state(seeds, params); state_g = env.sample_random_goal_state(seeds, state_0, params); goal = ObsGoal(env.reset(...))
  dset_final:    state_0 = an episode's first state; state_g = its last real state (get_seq_length); goal = ObsGoal(env.reset(seeds, state_g, params)) — the env's own end state is the goal
  file:          TaskSpec.load(task_spec_path, env_name)
session:   obs_0 = env.reset(seeds, state_0, params); run_episode(agent, env, obs_0, goal, action_spec, tasks=state_g)   # tasks = [None] * B if state_g is None
           per-sample: the same three calls on SyncVectorAgentEnv([lambda: env.sub_env(i)]), one episode per sample
report (planning/report.py)
  summarize(episode) -> {"success_rate", "mean_<metric>"}     # metrics at the reach block's end, else the last executed step
  save_video(episode, obs_g, wm, ...), save_latents(...)      # kept simulator frames vs the model's imagined rollout
```

## Rules

### Contract assumptions

The contract assumes four things and nothing more.

- **State.** The state is a flat vector that, with the episode's params,
  determines the frame, and every env here has one.
- **Criterion.** The criterion is a function of one state and one task. It
  judges against the task the episode passes in, never against a goal the env
  carries in its own state, so the verdict cannot disagree with the goal the
  agent was shown. Meta-World is the one exception. Its verdict is
  Meta-World's own success flag, carried in the current state, and the goal
  state feeds only diagnostic metrics.
- **Actions.** Actions are `(T, A)` arrays applied incrementally to a live sim.
- **Observations.** Observations are a dict of arrays with env-defined keys.

It does not assume a goal vector in the criterion, a gymnasium surface,
proprioception, a random task distribution, per-episode params, determinism,
or exact restore. Each of those is per-env and either opt-in or absent.

### Data flow rules

- **Arrays.** Envs take and return numpy arrays, and torch stays above the env
  boundary. `Feedback.executed` is the one torch field, and the episode fills
  it.
- **Tasks.** The task is a value, not env state. `evaluate(state, task)` takes
  both and remembers neither, so no call's meaning depends on an earlier one.
  A replay that has no task, such as a task source replaying dataset actions,
  is `reset` then `step` with nothing to evaluate.
- **Sim-free evaluation.** `evaluate` never needs a sim, so lazy-sim envs
  (ManiSkill) do not boot for it. That lets the criterion tests, and reward
  callbacks in dataloader workers, score stored states. Each env's criterion is
  a science constant with a page under [docs/envs/](../envs/) and a
  `TestSuccessCriterion` boundary suite.
- **Episode record.** The episode sits between the env and the agent and keeps
  the record. States, params and goal states flow into it, and `Feedback` flows
  out to the agent. The reports read everything they say from its ledger.
  Nothing is re-executed, so metrics and videos describe the trajectory that
  produced the success flags.
- **Rewards.** The boundary carries no rewards, dones or infos, and `step`
  returns only frames and states.
  [TBD #4](../tbd.md#4-no-rewards-on-feedback-envscorepy) records this
  decision.

### Extension rules

- **Two ABCs.** `AgentEnv` is for env authors and `VectorAgentEnv` for
  consumers, one ABC per shape. A missing method fails at instantiation.
- **Knobs.** Knobs are kwargs. Whatever an env can vary, such as block shape
  and colors, maze spec and dynamics scales, or wall and door, is a constructor
  argument that the env's config group sets under `env.kwargs`. So
  `env.kwargs.shape=L` is a shape shift, and an unknown knob is a `TypeError`.
  Per-episode knobs repeat as keyword-only arguments of `reset` and override
  the constructor value for that episode, and a knob left out reverts to it.
- **Corruption.** Corruption is a sensor property, identical for every env.
  When `corruption` is set (plan-level `corruption:` key), `make_env` installs
  `CorruptionWrapper` around whatever env it built. Each frame is rendered and
  corrupted once, and the episode prepends its own copy of the acted-on frame.
- **New envs.** Adding an env takes one wrapper with the three verbs, plus the
  two samplers if it has a random task distribution. It also takes one
  `register_env` entry, one criterion test pinning `evaluate` against dataset
  states, and one page under `docs/envs/`.

## Gymnasium integration

- The ids `jepa_agent/PushT-v0` and `jepa_agent/PushObj-v0` expose the raw sim
  (`PushTEnv`). The `AgentEnv` composes it at `.sim` and is not itself a
  `gymnasium.Env`.
- `AsyncVectorAgentEnv` needs that composed sim. Its worker shim reads the
  sim's spaces and adapts the `AgentEnv` to the surface
  `gymnasium.vector.AsyncVectorEnv` requires. Because gymnasium's `call()`
  broadcasts identical arguments to every worker, the shim slices the batched
  seeds, states, params and actions down to its own row. Without the shim every
  worker would run env 0's episode, and the Async == Sync equivalence test
  guards against that.
- Only PushT and PushObj have a gymnasium surface. Every other env sets
  `env.sync_only` and vectorizes in process.
- Mazes run on a standalone `PointMazeEnv` that drives `mujoco>=3.2`
  directly. It writes the maze's MJCF as an XML string at construction, with
  the dynamics knobs applied, and loads it with
  `mujoco.MjModel.from_xml_string`.

## Rendering

This section is the single source of truth for the `MUJOCO_GL` backend.

- CI (no GPU) uses `MUJOCO_GL=osmesa` with apt `libosmesa6-dev`.
- GPU nodes use `MUJOCO_GL=egl`.
