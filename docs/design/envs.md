# Environment API design

Every environment in jepa-agent sits behind one small interface, so a planner,
an evaluation run or a data script can use any of them the same way. You build
an env by name, reset it to a state, step it with a batch of actions, and ask
it whether a state reaches a goal.

## Using an env

`make_env` builds an env from its registered name and constructor arguments,
which each env page under [docs/envs/](../envs/) lists.

```python
import numpy as np

from jepa_agent.envs.registration import make_env

env = make_env("pusht", shape="L", corruption="blur")
start = env.sample_random_start_state(seed=0)
goal = env.sample_random_goal_state(seed=0, start_state=start)

obs, state = env.reset(0, start)
actions = np.tile(start[2:4], (5, 1))  # push toward the block's start position
obs, states = env.step(actions)
result = env.evaluate(states[-1], goal)
print(obs["visual"].shape, states.shape, result.success, sorted(result.metrics))
```

`step` returns one observation and one state per action, and `evaluate` judges
a single state against a goal, with a success flag and a few metrics.
Observations are a dict of arrays, such as `visual` frames and `proprio`
vectors.

## Gym view

`jepa_agent.make` wraps an env as a `gymnasium.Env` that runs one
goal-reaching episode with one env action per step. `reset` returns the first
frame, with the goal frame in `info["goal"]`. `step` judges the resulting state
with the env's own `evaluate`. The reward is the success indicator,
`terminated` is the verdict at that step, and `info["metrics"]` holds the env's
diagnostics.

```python
import jepa_agent as ja

env = ja.make("pusht", max_env_steps=200)
obs, info = env.reset(seed=0)
goal = info["goal"]
done = False
while not done:
    action = env.action_space.sample()  # an agent's action goes here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

The `tasks` argument says where episodes come from.

- `"random"`, the default, draws the start and goal from the env's own
  samplers. An env without a random task distribution, such as Meta-World,
  needs `tasks`.
- A list of `Task` rows is used in order, wrapping around, and `reset(seed=s)`
  runs task `s` modulo the list's length. `TaskSpec.rows()` gives the rows of a
  planning run's task file, so a gym loop can run the tasks a benchmark scored.
- `None` runs with no goal, reward or termination, for data collection and
  free play.

You can also pass one task to `reset` as `options={"task": task}`. A task's
stored goal frame is shown as is, and a goal frame is rendered only when the
task has none.

`max_env_steps` sets `truncated` after that many env actions. It is separate
from the `max_episode_steps` argument of the ManiSkill, OGBench and Meta-World
envs, which bounds their own simulators.

`env.world` is the env under the gym view, or `env.unwrapped.world` through
`gymnasium.make`. The ids `jepa_agent/PushT-v1` and `jepa_agent/PushObj-v1`
build the same view and forward `tasks=` and `max_env_steps=`. `import
jepa_agent` does not register them, so import the registration module first.

```python
import gymnasium

import jepa_agent.envs.registration  # registers the jepa_agent/* ids

env = gymnasium.make("jepa_agent/PushT-v1")
```

The batched counterpart, with the same env and verdicts, is the episode in
[agents.md](agents.md).

## Knobs and shifted evaluation

Anything an env can vary is a constructor argument, such as the PushT block's
shape and colors, the maze layout and its dynamics scales, or the TwoRoom wall
and door. In a config you set them under `env.kwargs`, so a distribution shift
is one override on the command line.

```bash
uv run python projects/adajepa/plan.py ... corruption=blur env.kwargs.shape=L
```

An argument the env does not have raises a `TypeError`. Some knobs can also be
passed to `reset` for a single episode, and revert to the constructor value
when you leave them out.

### Sensor corruption

Image corruption models a degraded camera. Setting `corruption` wraps whatever
env was built, so every consumer sees the same corrupted frames. The options
are `blur`, `snp1`, `snp5` (salt-and-pepper noise) and `dark`.

## Design reasons

### Task kept outside the env

An env is a world plus a way to judge a state, and it does not store the goal
of the current episode. The episode that runs the agent holds each goal and
passes it to `evaluate`, so the verdict is always measured against the goal the
agent was shown.

Meta-World is the one exception. Its verdict is Meta-World's own success flag,
which is part of the current state, and the goal state only feeds diagnostic
metrics.

### Evaluation without a simulator

`evaluate` needs only the state and the goal, so it can score stored dataset
states without booting a sim. Each env's success criterion is a fixed
constant, documented on its page under [docs/envs/](../envs/) and pinned by a
`TestSuccessCriterion` test.

### One record per episode

The episode records the actions, frames, metrics and success flags, and the
reports read from that record. Nothing is re-run to make a plot or a video, so
they show the same trajectory that produced the success flags.

`step` returns only frames and states, with no rewards, dones or infos,
because the JEPA world models plan toward goals.
[TBD #4](../tbd.md#4-no-rewards-on-feedback-envscorepy) records this decision.

### Numpy at the boundary

Envs take and return numpy arrays, and torch stays on the model side, so
simulator code never handles tensors.

## Batched execution

Planning runs many episodes at once through a vector env, which steps a batch
of envs in lockstep. Only PushT and PushObj can run the batch in subprocesses.
The rope env batches its worlds inside one Isaac Lab simulator, which needs
`agent.per_sample=false`.

```text
# sketch of build_vector_env and its caller in jepa_agent/planning/runner.py
if env.vector_cls:  # the rope env: one simulator holds the whole batch
    require agent.per_sample == false
    env = vector_cls(num_envs=n_evals, corruption=corruption, **env.kwargs)
elif env.sync_only or agent.per_sample:
    env = SyncVectorAgentEnv(n_evals envs from make_env)  # one process
else:
    env = AsyncVectorAgentEnv(n_evals envs from make_env)  # a subprocess per env: PushT, PushObj
```

## Adding an env

1. A wrapper class that implements `reset`, `step` and `evaluate`, plus the
   samplers `sample_random_start_state` and `sample_random_goal_state` if the
   env has a random task distribution.
2. A `register_env` entry in `src/jepa_agent/envs/registration.py`.
3. A config file under `src/jepa_agent/configs/env/` that lists its
   constructor arguments.
4. A `TestSuccessCriterion` test that pins `evaluate` against dataset states.
5. A page under `docs/envs/`.

## Rendering backends

MuJoCo envs need a GL backend, which you choose with `MUJOCO_GL` and
`PYOPENGL_PLATFORM`. GPU nodes set both to `egl`, as the cluster `env.sh`
template does. CI has no GPU, so it sets both to `osmesa` and installs apt
`libosmesa6`.
