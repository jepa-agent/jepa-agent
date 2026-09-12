# Environment API design

How `jepa_agent.envs` exposes environments to the episode driver, the goal
sources, and the reports: one small contract, evaluation goals held by the episode,
success judged by the env and applied by the episode, and
batched execution behind a matching vector contract. Sensor corruption lives at
the env boundary, and vectorization is two implementations of one contract.

## Composition

An env is a world plus a way to judge a state under a task, behind one
contract; it remembers nothing about an episode. The episode holds the evaluation goals,
so `env.evaluate(states, goals)` inside it is the only place a goal and a live
state meet; it is also the only thing that builds a `Feedback` and the only
record of what happened. Nothing is ever re-executed.

```
 dataset[i] ─► (obs, act, state, params)     task source ─► TaskSpec(state_0, state_g, params, goal)
                                                                 │
 session   env.reset(seeds, state_0, params)
           run_episode(agent, env, obs_0, task.goal, action_spec, eval_goals=state_g)     ▼
           ┌────────────────── BatchEpisode.step — the seam ────────────────────────────┐
           │ agent.act(view) ─► actions ─► action_spec.to_env ─► env.step ─► obses (B,T,…), states (B,T,S)
           │                                       env.evaluate(states, goals) ─► success, metrics (B,T)
           │ Feedback(obs=[last_obs | obses], success) ─► agent.adapt        states stay in here
           └────────────────────────────────────────────────────────────────────────────┘
 report    summarize(episode) ─► success_rate, metrics;  save_video(episode, obs_g, wm)   (reads the ledger)
```

```python
# envs/core.py — numpy only; torch never crosses
ObsDict = dict[Modality, np.ndarray]           # Modality.VISUAL / Modality.PROPRIO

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
    def evaluate(self, state: (S,), goal) -> EvalResult          # the criterion, pure and sim-free: state + goal in, verdict out; nothing remembered
    def sample_random_start_state(self, seed, **params) -> (S,)                    # opt-in: a random start; raises where there is no start distribution
    def sample_random_goal_state(self, seed, start_state: (S,), **params) -> (S,)   # opt-in: a random goal for that start (tasks may couple the two)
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
# all four judge success against the supplied task; ManiSkill keeps its task objects (make_env, build_state, restore, eval, goal_from_init)
```

```python
# envs/registration.py
register_env(name, factory)
make_env(name, corruption: str | None = None, **kwargs) -> AgentEnv    # factory(**kwargs); CorruptionWrapper when asked

# envs/corruption.py
CorruptionWrapper(env: AgentEnv, corruption, level=None, seed=None)    # an AgentEnv over an AgentEnv
    reset, step:                              corrupt the "visual" frames
    evaluate, sample_*, close:                delegate
```

```python
# envs/vector.py — leading axis = env index; no gymnasium
class VectorAgentEnv(ABC):
    num_envs: int
    def reset(self, seeds, states: (B, S), params: Sequence[Mapping] | None = None) -> (ObsDict, (B, S))
    def step(self, actions: (B, T, A)) -> (ObsDict (B, T, ...), (B, T, S))
    def evaluate(self, states: (B, *, S), goals) -> dict[str, np.ndarray]   # one goal per member -> {"success": (B, *), <metric>: (B, *)}
    def sample_random_start_state(self, seeds, params=None) -> (B, S)
    def sample_random_goal_state(self, seeds, start_states: (B, S), params=None) -> (B, S)
    def sub_env(self, index: int) -> AgentEnv                            # one member env, for per-sample protocols
    def close(self) -> None

SyncVectorAgentEnv(env_fns)      # in-process loop

# envs/vector_async.py — the one env module that imports gymnasium
AsyncVectorAgentEnv(env_fns)     # gymnasium AsyncVectorEnv; the worker shim slices its own row for each *_batched call
```

```python
# agents/episode.py — the seam and the record (docs/design/agents.md)
class BatchEpisode:
    def __init__(self, env: VectorAgentEnv, obs_0, action_spec, *, eval_goals, budget_replans, n_taken_fs_actions,
                 keep_env_stride_frames=False)              # eval_goals: one per episode, held here, never shown to the agent
    def step(self, actions: (n, k, A_fs), episode_idx=None) -> Feedback:
        full = scatter into (B, k, A_fs); finished episodes get the no-op
        obses, states = self.env.step(self.action_spec.to_env(full))
        verdicts = self.env.evaluate(states, self.eval_goals)                 # the one place a goal and a live state meet
        record actions, frames (fs stride; env stride if kept), metrics, sticky done, reach step
        return Feedback(obs=prepend(last_obs, obses)[idx], success[idx], executed=actions, episode_idx=idx)

# planning (planning/tasks.py)
TaskSpec(environment, state_0, state_g, params, goal, goal_H, seeds)    # states are privileged; goal is shown to the agent
  save(path) / load(path, environment=None)                            # endpoint NPZ + shared environment YAML; optional exact config assertion
data:      dset[i] -> (obs, act, state, params)                            # the fourth element is the env's reset params
task sources (TASK_SOURCES; a new suite = one new entry)
  replay (dset, random_action, segments):  env.reset(seeds, state_0, params); obses, states = env.step(actions); state_g, obs_g = the last
  random_state:  state_0 = env.sample_random_start_state(seeds, params); state_g = env.sample_random_goal_state(seeds, state_0, params); obs_g = env.reset(...)
  trajectories:  TaskSpec.from_trajectories(environment=..., trajectories=..., starts=..., goals=..., seeds=...)
  file:          TaskSpec.load(task_spec_path)  # restore environment and seeds before constructing the runtime
session:   obs_0 = env.reset(seeds, state_0, params); run_episode(agent, env, obs_0, task.goal, action_spec, eval_goals=state_g)
           per-sample: the same three calls on SyncVectorAgentEnv([lambda: env.sub_env(i)]), one episode per sample
report (planning/report.py)
  summarize(episode) -> {"success_rate", "mean_<metric>"}     # metrics at the reach block's end, else the last executed step
  save_video(episode, obs_g, wm, ...), save_latents(...)      # kept simulator frames vs the model's imagined rollout
```

## Environment configs, trajectories, and tasks

The runtime receives goals directly: `agent.reset(goal)` and
`env.evaluate(state, goal)`. The current environments score against a goal
state; the agent receives its corresponding observations as `ObsGoal`.
`TaskSpec` belongs to preparation and save/load; neither runtime interface
takes that record.

`TaskSpec.goal` is the value passed to `agent.reset`: an `ObsGoal` for recorded
or sampled target observations, or a `TextGoal` for an instruction. The current
JEPA planner accepts `ObsGoal`. Goal arrays use `Modality` enum keys in memory;
files store the enum's string values and restore enum keys when loaded.
`goals.py` and `modalities.py` require no Torch or simulator imports. Version-3
task files record the goal format; existing version-2 observation tasks still load.

`EnvConfig` (`envs/config.py`) reuses the existing `env.name` / `env.kwargs`
schema and adds sensor corruption name, level, and seed. It has no model,
dataset, worker count, or vectorization policy. `resolve()` fills defaults from
the registered constructor signature without constructing a simulator, so a
saved config pins defaults that were previously implicit in Python. Registrations
can name a lazy `module:class`; custom factories should expose their defaults in
their signature. Existing Hydra env groups remain valid, and
`env_config_path=world.yaml` loads a standalone reusable definition.

Data is a `Trajectory` (`data/trajectory.py`): observations, actions, optional
states, and episode params. For T actions there are T+1 observations/states;
action t connects frames t and t+1. Images are raw environment HWC pixels and
actions are raw environment units at the environment stride. There is no task,
goal, model normalization, or frame skip in a trajectory. Loading its numeric
NPZ needs neither Torch nor a simulator. Collection provenance, including a
shared environment YAML, can accompany the trajectory files once per collection.
This is a portable record, not a migration of all existing training datasets.
Their normalized `(obs, actions, states, params)` tuples still work; task sources
adapt actions and record raw observations during replay.

A `TaskSpec` (`planning/task_spec.py`) binds the environment to selected
trajectory endpoints. Its serialization also works without Torch or a simulator:

```python
from jepa_agent.data.trajectory import Trajectory
from jepa_agent.envs.config import EnvConfig
from jepa_agent.planning.task_spec import TaskSpec

world = EnvConfig(name="pusht", kwargs={"color": "Red"}).resolve()
world.save("world.yaml")
trajectory = Trajectory.load("episode.npz")  # captured under this world's settings
first = TaskSpec.from_trajectories(
    environment=world,
    trajectories=[trajectory],
    starts=[5],
    goals=[25],
    seeds=[1],
)
first.save("tasks/first.npz")
second = TaskSpec.from_trajectories(
    environment=world,
    trajectories=[trajectory],
    starts=[10],
    goals=[30],
    seeds=[2],
)
second.save("tasks/second.npz")
```

Both task files reference the same `tasks/env-<sha256>.yaml`. A task NPZ contains
start/goal states, captured goal observations, per-episode params, seeds, and
horizon. References are relative, so move the task files and their shared YAML
together. The config hash is verified at load; an edited config or an explicitly
requested incompatible environment raises before execution. Version-1/unversioned
task artifacts must be regenerated because they lack semantic context and seeds.

`save(save_trajectories=True)` additionally writes reusable demonstrations to
`<task-stem>.trajectories/*.npz`, referenced by path and content hash. Their arrays
stay outside the task NPZ. The default saves endpoints only. To use saved
reference actions for debug warm starts, enable `save_task_trajectories=true`
when preparing the source run. `ActionSpaceSpec` converts those raw actions to
the current model's normalization and frame skip only when used.

`task_source=trajectories trajectory_paths=[episode.npz] n_evals=1
trajectory_start=5 goal_H=20` makes the same endpoint selection through the
planning runner. Captured goal frames are used directly, so supply the matching
environment config. Existing `dset`, `random_action`, and `segments` sources
continue to replay and use the replay endpoint; they do not silently switch to
the original dataset's final frame. Replay tasks preserve the original reset
input separately from the first state emitted by reset.

The preparation precedence is constructor defaults < recorded episode params <
`env_kwargs_override`. Overrides are copied and normalized before sampling or
replay, and reach every generated source. Dataset adapters return plain episode
metadata; the TwoRoom loader converts its scalar tensors to Python ints.

`task_source=file` restores the saved environment and episode seeds before
building a vector runtime. Its environment takes precedence over the run's
`env` group; an explicit `env_config_path` acts as a compatibility assertion.
`n_evals` must match the saved batch. Saved tasks and captured-trajectory tasks
reject episode overrides: prepare/replay a new task to change its world and goal
image together. The runner still obtains model normalization from its configured
dataset (or the existing segment stats stub); task loading itself does not sample
or decode that dataset.

These state vectors are reset inputs, not exact simulator snapshots. PushT omits
block velocity and ticks physics on reset; ManiSkill restores object poses with
zero object velocity. Recorded observations remain authoritative. A seeded
corruption is reproducible under its wrapper semantics; `corruption_seed: null`
retains a fresh noisy sensor. A resolved config pins constructor/sensor values,
not simulator code or dependency versions.

## Rules

What the contract assumes, and nothing more:

- **A flat state vector** for reset and evaluation. Its interpretation also
  needs the environment config and episode params. It need not contain every
  simulator variable or reproduce a previously captured frame exactly.
- **The criterion is a function of one state and one task.** Envs whose sim
  computes the verdict carry it in the state vector and ignore the task.
- **Actions are `(T, A)` arrays applied incrementally** to a live sim.
- **Observations are a dict of arrays** with env-defined keys.

It does not assume a goal vector in the criterion, a gymnasium surface,
proprioception, a random task distribution, per-episode params, determinism,
or exact restore. Each of those is per-env and either opt-in or absent.

- **Numpy in, numpy out.** Torch stays above the env boundary;
  `Feedback.executed` is the one torch field, and the episode fills it.
- **The task is a value, not env state.** `evaluate(state, goal)` takes both
  and remembers neither, so no call's meaning depends on an earlier one; a
  replay that has no task (a task source replaying dataset actions) is `reset`
  then `step` with nothing to evaluate.
- **`evaluate` never needs a sim.** Lazy-sim envs (ManiSkill) do not boot for
  it, which is what lets the criterion tests — and reward callbacks in
  dataloader workers — score stored states. Each env's criterion is a science
  constant with a page under [docs/envs/](../envs/) and a `TestSuccessCriterion`
  boundary suite.
- **The episode is the seam and the record.** States, params, and goal states
  flow into it; `Feedback` flows out to the agent; everything the reports
  say is read from its ledger. Nothing is re-executed, so metrics and videos
  describe the trajectory that produced the success flags.
- **No rewards, dones, or infos at the boundary.** `step` returns frames and
  states. When a consumer needs rewards, they go on `step`'s return and on
  `Feedback` (docs/tbd.md).
- **Two ABCs, one per shape.** `AgentEnv` for env authors, `VectorAgentEnv` for
  consumers. A missing method fails at instantiation.
- **Knobs are kwargs.** Whatever an env can vary — block shape and colors,
  maze spec and dynamics scales, wall and door — is a constructor argument
  listed in the env's config group. `env.kwargs.shape=L` changes the default;
  `env_kwargs_override={shape: L}` forces the shift even when dataset episodes
  specify their own shape. Unknown knobs raise `TypeError`. Per-episode knobs
  repeat on `reset` and the samplers; omission uses the constructor default.
  Explicit `goal_color: null` clears a PushT goal-color override. Sampling uses
  the passed layout without consulting or changing a previous episode.
- **Corruption is a sensor property**, identical for every env: `make_env`
  installs `CorruptionWrapper` around whatever env it built when `corruption`
  is set (plan-level `corruption:` key). Each frame is rendered and corrupted
  once; the episode prepends its own copy of the acted-on frame.
- **Adding an env** is one wrapper with the three verbs (plus the two samplers if
  it has a random task distribution), one `register_env` entry, one criterion
  test pinning `evaluate` against dataset states, and one page under
  `docs/envs/`.

## Gymnasium integration

- The ids `jepa_agent/PushT-v0` and `jepa_agent/PushObj-v0` expose the raw sim
  (`PushTEnv`); the `AgentEnv` composes it at `.sim` and is not itself a
  `gymnasium.Env`.
- `AsyncVectorAgentEnv` needs that composed sim: its worker shim reads the
  sim's spaces and adapts the `AgentEnv` to the surface
  `gymnasium.vector.AsyncVectorEnv` requires. gymnasium's `call()` broadcasts
  identical arguments to every worker, so the shim slices the batched seeds,
  states, params, and actions down to its own row — without it every worker
  would run env 0's episode (guarded by the Async == Sync equivalence test).
  The registry marks envs without a gymnasium surface (mazes, TwoRoom,
  ManiSkill) as synchronous. `env.sync_only` may also force in-process execution;
  it is runtime policy and is not saved in the semantic environment config.
- Mazes run on Gymnasium's `MujocoEnv` with `mujoco>=3.2`; runtime MJCF
  generation uses `mujoco.MjSpec` (the dynamics knobs live there).

## Rendering (single source of truth)

- CI (no GPU): `MUJOCO_GL=osmesa` with apt `libosmesa6-dev`.
- GPU nodes: `MUJOCO_GL=egl`.
