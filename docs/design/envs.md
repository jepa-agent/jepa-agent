# Environment API design

`AgentEnv` owns simulation and the success criterion. `BatchEpisode` records
the executed rollout and gives the agent observations and verdicts. Goals are
passed directly; preparation returns reset inputs and goals in a plain mapping.
See [agents.md](agents.md) for agent/planner details and [../envs/](../envs/) for
simulator state layouts and success criteria.

## Structure

```text
 dataset / trajectories / samplers / saved evaluation
                         │
 prepare_episode ──► reset inputs + agent goal + evaluation goals
                         │
 session      env.reset(seeds, state_0, params)
              run_episode(agent, env, obs_0, goal, action_spec, eval_goals=state_g)
                         │
 driver       agent.reset(goal)
              ┌──────────────────── each replan ──────────────────────┐
              │ agent.act(view) → actions → episode.step(actions)     │
              │   scatter live rows → action_spec.to_env → env.step   │
              │   env.evaluate(states, eval_goals) → record → Feedback│
              │ agent.adapt(feedback)                                 │
              └───────────────────────────────────────────────────────┘
 report       summarize(episode); save_video(...); save_latents(...)
```

### Environment and transition values

The environment boundary uses NumPy. Images are raw HWC pixels; actions use
simulator units. These outlines omit constructor defaults and implementation.

```python
# modalities.py; envs/core.py
ObsDict = dict[Modality, np.ndarray]


@dataclass(frozen=True)
class EvalResult:
    success: bool
    metrics: dict[str, float]


@dataclass
class Feedback:
    obs: ObsDict  # (n, T+1, ...), including the acted-on frame
    success: np.ndarray  # (n, T), one verdict per environment step
    executed: Tensor  # (n, T_fs, A_fs), agent actions filled by the episode
    episode_idx: np.ndarray  # (n,), batch rows covered by this feedback


class AgentEnv(ABC):
    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]: ...
    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]: ...
    def evaluate(self, state: np.ndarray, goal: Any) -> EvalResult: ...
    def sample_random_start_state(self, seed: int) -> np.ndarray: ...
    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...
```

`reset` takes one state `(S,)`; concrete wrappers also accept their per-episode
kwargs. `step` takes `(T, A)` actions and returns T observations and `(T, S)`
states. `evaluate` is pure and simulator-free. Current environments score
against a goal state; the agent receives its captured observations as `ObsGoal`,
with `Modality` keys and `(B, 1, ...)` arrays. Random-state samplers are optional.

| Wrapper | Constructor settings | Per-episode reset/sampling kwargs |
|---|---|---|
| `PushTAgentEnv` | Rendering, velocity/target observations, shape, colors | `shape`, `color`, `agent_color`, `goal_color` |
| `PointMazeAgentEnv` | Maze, rendering, target/reward settings, density/damping | None |
| `TwoRoomAgentEnv` | Rendering, device, wall/door layout | `wall_location`, `door_location` |
| `ManiSkillAgentEnv` | Task implementation, image size, action repeat, step limit | None |

```text
register_env(name, factory)
make_env(name, corruption=..., **kwargs) → AgentEnv

CorruptionWrapper(AgentEnv)
  owns: env, corruption settings
  reset / step: corrupt visual frames
  evaluate / sample_* / close: delegate to env
```

### Vector execution

```python
# envs/vector.py
class VectorAgentEnv(ABC):
    num_envs: int

    def reset(self, seeds, states, params=None) -> tuple[ObsDict, np.ndarray]: ...
    def step(self, actions) -> tuple[ObsDict, np.ndarray]: ...
    def evaluate(self, states, goals) -> dict[str, np.ndarray]: ...
    def sample_random_start_state(self, seeds, params=None) -> np.ndarray: ...
    def sample_random_goal_state(self, seeds, start_states, params=None) -> np.ndarray: ...
    def sub_env(self, index: int) -> AgentEnv: ...
    def close(self) -> None: ...


class SyncVectorAgentEnv(VectorAgentEnv): ...  # in-process member environments


# envs/vector_async.py
class AsyncVectorAgentEnv(VectorAgentEnv): ...  # Gymnasium subprocess workers
```

Vectorization adds the batch axis: actions `(B, T, A)`, states `(B, T, S)`, and
one goal per environment. `evaluate` returns `success` and metrics shaped
`(B, T)` for a block, or `(B,)` for one state per member. Each asynchronous worker
receives its own batch row. The registry, `env.sync_only`, and the per-sample
agent setting determine execution policy; these are outside the saved world
config. PushT/PushObj wrappers compose raw Gymnasium sims at `.sim`.

### Episode, session, and reports

```text
BatchEpisode                                      agents/episode.py
  env: VectorAgentEnv
  action_spec: ActionSpaceSpec
  eval_goals: one per episode, outside the agent's view
  ledger: actions, observations, optional raw frames, metrics, done, reach steps, logs
  step(actions, episode_idx=None) → Feedback

run_episode(agent, env, obs_0, goal, action_spec, *, eval_goals,
            max_replans=None, max_env_steps=None, keep_env_stride_frames=False)
  → BatchEpisode

PlanningSession                                   planning/session.py
  owns: environment config, env, model, preprocessor, action_spec, planner, agent
  inputs: state_0, params, eval_seed, goal, eval_goals, goal_H, reference_actions
  perform_planning() → metrics
  batched: reset → run_episode
  per-sample: the same calls on each sub_env, with independent adaptation

report                                            planning/report.py
  summarize(episode) → success_rate, mean_<metric>
  save_video(episode, obs_g, wm, ...)
  save_latents(episode, obs_g, wm, ...)
```

`ActionSpaceSpec` converts normalized, frame-skipped Torch actions to raw
simulator actions. `BatchEpisode.step` scores every executed state and builds
`Feedback`. Privileged states and evaluation goals stay outside `EpisodeView`.
The session adds the singleton time axis to reset observations before calling
`run_episode`. Reports use recorded frames and metrics without replaying.

## Reusable configuration and data

```text
EnvConfig                                         envs/config.py
  name, kwargs, corruption, corruption_level, corruption_seed
  resolve() → constructor/sensor defaults filled without building a simulator
  save(path) / load(path) → YAML

Trajectory                                        data/trajectory.py
  observations: dict[Modality, ndarray]             (T+1, ...), raw HWC images
  actions: ndarray                                (T, A), environment units
  states: ndarray | None                          (T+1, S)
  params: dict                                    episode layout/context
  select(start, goal) → captured interval
  save(path) / load(path) → numeric NPZ, no Torch or simulator dependency

TrajDataset(ABC)                                   data/traj_dataset.py
  __len__() → trajectory count
  __getitem__(index) → observations, actions, states, params
  get_seq_length(index) → frame count
```

`prepare_episode(task_source, ctx)` supplies the session's reset inputs and
goals. Its context uses `TrajDataset` directly. Dataset adapters provide normalized `(obs, actions, states, params)`;
replay converts actions back to environment units.

| `task_source` | Preparation |
|---|---|
| `dset`, `random_action`, `segments` | Replay actions and capture the endpoint |
| `random_state` | Sample under episode params, then render the goal |
| `trajectories` | Select captured frames without replay |
| `file` | Load `evaluation_path=.../evaluation.yaml` |

Each run saves `evaluation.yaml`: reset states, evaluation targets, params,
seeds, and horizon. Long observations live in `evaluation.goal.npz`; a text goal
lives directly in YAML. The config references a shared `env-<hash>.yaml`, reusable
through `env_config_path`. `save_trajectories=true` also exports reference
recordings to `evaluation.trajectories/*.npz`. References are relative and
hash-checked. Earlier task NPZ files must be regenerated.

File-based repeats restore the environment before construction and saved seeds
before reset. `n_evals` must match; an explicit `env_config_path` asserts a config
match. Recorded-frame selection uses `trajectory_paths`, `trajectory_start`, and
`goal_H`, with the matching environment config. Reference actions stay in raw
units; debug warm starts use the current `action_spec`. Model normalization still
comes from the configured dataset or segment stats stub.

## Parameters and restoration

Constructor defaults < recorded episode params < `env_kwargs_override`.
Preparation resolves params before sampling/replay; omitted reset kwargs revert
to constructor defaults. Unknown kwargs raise `TypeError`; `goal_color: null`
clears a PushT goal-color override. Captured goals reject new episode overrides
because their images describe the original world. Corruption is applied by the
environment wrapper; a null corruption seed requests fresh noise.

State vectors are reset inputs, not complete simulator snapshots. PushT ticks
physics during reset and omits block velocity; ManiSkill restores object poses
with zero velocity. Preparation keeps the original reset input and captured goal
frame. The episode starts from its own reset's observation.

To add an environment, implement `AgentEnv`, register its factory, test the
criterion, and document the state/action layouts under `docs/envs/`.
