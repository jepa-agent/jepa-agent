# Environment API design

How `jepa_agent.envs` exposes environments to the episode driver, the goal
sources, and the reports: one small contract, the goal bound on the env apart
from the world reset, success judged by the env and applied by the episode, and
batched execution behind a matching vector contract. Sensor corruption lives at
the env boundary, and vectorization is two implementations of one contract.

## Composition

An env is world plus task behind one contract. The episode is the only place a
goal and a live state meet, the only thing that builds a `Feedback`, and the
only record of what happened. Nothing is ever re-executed.

```
 dataset[i] ─► (obs, act, state, params)     goal source ─► PlanTargets(obs_0, obs_g, state_0, state_g, params)
                                                                 │
 session   env.bind_goal(state_g)   env.reset(seeds, state_0, params)
           run_episode(agent, env, obs_0, ObsGoal(obs_g), spec) ▼
           ┌────────────────── BatchEpisode.step — the seam ────────────────────────────┐
           │ agent.act(view) ─► actions ─► spec.to_env ─► env.step ─► obses (B,T,…), states (B,T,S)
           │                                              env.evaluate(states) ─► success, metrics (B,T)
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
    def bind_goal(self, goal_state: (S,)) -> None                # task: this episode's target; an env whose task lives in the world stores nothing
    def reset(self, seed: int, state: (S,)) -> (ObsDict, (S,))   # world: restore; per-episode knobs are keyword-only args, reverting to the constructor value when left out
    def step(self, actions: (T, A)) -> (ObsDict, (T, S))         # advance the live sim; T frames, T states
    def evaluate(self, state: (S,)) -> EvalResult                # the criterion, pure and sim-free; raises if it needs a goal and none is bound
    def sample_random_start_state(self, seed) -> (S,)                    # opt-in: a random start; raises where there is no start distribution
    def sample_random_goal_state(self, seed, start_state: (S,)) -> (S,)   # opt-in: a random goal for that start (tasks may couple the two)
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
# all four judge success against the bound goal; ManiSkill keeps its task objects (make_env, build_state, restore, eval, goal_from_init)
```

```python
# envs/registration.py
register_env(name, factory)
make_env(name, corruption: str | None = None, **kwargs) -> AgentEnv    # factory(**kwargs); CorruptionWrapper when asked

# envs/corruption.py
CorruptionWrapper(env: AgentEnv, corruption, level=None, seed=None)    # an AgentEnv over an AgentEnv
    reset, step:                              corrupt the "visual" frames
    bind_goal, evaluate, sample_*, close:     delegate
```

```python
# envs/vector.py — leading axis = env index; no gymnasium
class VectorAgentEnv(ABC):
    num_envs: int
    def bind_goal(self, goal_states: (B, S)) -> None
    def reset(self, seeds, states: (B, S), params: Sequence[Mapping] | None = None) -> (ObsDict, (B, S))
    def step(self, actions: (B, T, A)) -> (ObsDict (B, T, ...), (B, T, S))
    def evaluate(self, states: (B, *, S)) -> dict[str, np.ndarray]      # {"success": (B, *), <metric>: (B, *)}; * = any leading shape
    def sample_random_start_state(self, seeds) -> (B, S)
    def sample_random_goal_state(self, seeds, start_states: (B, S)) -> (B, S)
    def sub_env(self, index: int) -> AgentEnv                            # one member env, for per-sample protocols
    def close(self) -> None

SyncVectorAgentEnv(env_fns)      # in-process loop

# envs/vector_async.py — the one env module that imports gymnasium
AsyncVectorAgentEnv(env_fns)     # gymnasium AsyncVectorEnv; the worker shim slices its own row for each *_batched call
```

```python
# agents/episode.py — the seam and the record (docs/design/agents.md)
class BatchEpisode:
    def __init__(self, env: VectorAgentEnv, obs_0, spec, *, budget_replans, n_taken_fs_actions,
                 keep_env_stride_frames=False)
    def step(self, actions: (n, k, A_fs), episode_idx=None) -> Feedback:
        full = scatter into (B, k, A_fs); finished episodes get the no-op
        obses, states = self.env.step(self.spec.to_env(full))
        verdicts = self.env.evaluate(states)                             # {"success": (B, T), metric: (B, T)}
        record actions, frames (fs stride; env stride if kept), metrics, sticky done, reach step
        return Feedback(obs=prepend(last_obs, obses)[idx], success[idx], executed=actions, episode_idx=idx)

# planning
PlanTargets(obs_0, obs_g, state_0, state_g, params, gt_actions, goal_H)   # params are saved with the targets
data:      dset[i] -> (obs, act, state, params)                            # the fourth element is the env's reset params
goal sources
  replay (dset, random_action, segments):  obs_0 = env.reset(seeds, init, params); obses, states = env.step(actions); goal = last
  random_state:  state_0 = env.sample_random_start_state(seeds); state_g = env.sample_random_goal_state(seeds, state_0); env.reset(...) renders both
session:   env.bind_goal(state_g); env.reset(seeds, state_0, params); run_episode(agent, env, obs_0, ObsGoal(obs_g), spec)
           per-sample: the same three calls on SyncVectorAgentEnv([lambda: env.sub_env(i)]), one episode per sample
report (planning/report.py)
  summarize(episode) -> {"success_rate", "mean_<metric>"}     # metrics at the reach block's end, else the last executed step
  save_video(episode, obs_g, wm, ...), save_latents(...)      # kept simulator frames vs the model's imagined rollout
```

## Rules

What the contract assumes, and nothing more:

- **A flat state vector** that, with the episode's params, determines the frame.
  Every env here has one.
- **The criterion is a function of one state** given the bound task. Envs whose
  sim computes the verdict carry it in the state vector.
- **Actions are `(T, A)` arrays applied incrementally** to a live sim.
- **Observations are a dict of arrays** with env-defined keys.

It does not assume a goal vector in the criterion, a gymnasium surface,
proprioception, a random task distribution, per-episode params, determinism,
or exact restore. Each of those is per-env and either opt-in or absent.

- **Numpy in, numpy out.** Torch stays above the env boundary;
  `Feedback.executed` is the one torch field, and the episode fills it.
- **`bind_goal` and `reset` are orthogonal.** `reset` restores the world and
  applies this episode's params; it never touches the goal. A goal-free replay
  (a goal source replaying dataset actions) is `reset` then `step` and never
  calls `evaluate`.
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
  listed in the env's config group, so `env.kwargs.shape=L` is a shape shift
  and an unknown knob is a `TypeError`. Per-episode knobs repeat as
  keyword-only arguments of `reset`, overriding the constructor value for that
  episode; a knob left out reverts to it.
- **Corruption is a sensor property**, identical for every env: `make_env`
  installs `CorruptionWrapper` around whatever env it built when `corruption`
  is set (plan-level `corruption:` key). Each frame is rendered and corrupted
  once; the episode prepends its own copy of the acted-on frame.
- **Adding an env** is one wrapper with the four verbs (plus the two samplers if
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
  Envs without a gymnasium surface (mazes, TwoRoom, ManiSkill) set
  `env.sync_only` and vectorize in process.
- Mazes run on Gymnasium's `MujocoEnv` with `mujoco>=3.2`; runtime MJCF
  generation uses `mujoco.MjSpec` (the dynamics knobs live there).

## Rendering (single source of truth)

- CI (no GPU): `MUJOCO_GL=osmesa` with apt `libosmesa6-dev`.
- GPU nodes: `MUJOCO_GL=egl`.
