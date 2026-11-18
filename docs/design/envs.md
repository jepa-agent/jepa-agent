# Environment API design

Every environment in jepa-agent sits behind one small interface, so a planner,
an evaluation run or a data script can use any of them the same way. You build
an env by name, reset it to a state, step it with a batch of actions, and ask
it whether a state reaches a goal. This page explains how to use that
interface and why it is shaped the way it is.

## Using an env

You build an env with `make_env`, passing its registered name and its
constructor arguments. Each env page under [docs/envs/](../envs/) lists the
names and arguments.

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

- `reset` restores the world to a given state and returns the first
  observation.
- `step` takes a sequence of actions and returns one observation and one state
  per action.
- `evaluate` judges a single state against a goal and returns a success flag
  plus a few metrics.

Observations are a dict of arrays, such as `visual` frames and `proprio`
vectors, and everything crossing the boundary is a numpy array.

## Knobs and shifted evaluation

Anything an env can vary is a constructor argument. Examples are the PushT
block's shape and colors, the maze layout and its dynamics scales, and the
TwoRoom wall and door. In a config you set them under `env.kwargs`, so a
distribution shift is one override on the command line.

```bash
uv run python projects/adajepa/plan.py ... corruption=blur env.kwargs.shape=L
```

An argument the env does not have raises a `TypeError`, so a typo fails at
once instead of running the default. Some knobs can also change for a single
episode. These are passed to `reset` and revert to the constructor value when
you leave them out, which is how dataset episodes with their own layouts are
replayed.

### Sensor corruption

Image corruption models a degraded camera, so it is a property of the sensor
rather than of any one env. Setting `corruption` wraps whatever env was built,
and every consumer then sees the same corrupted frames. The options are
`blur`, `snp1`, `snp5` (salt-and-pepper noise) and `dark`. Each frame is
rendered and corrupted once.

## Design reasons

Four choices shape the interface.

### Task kept outside the env

An env is a world plus a way to judge a state. It does not store the goal of
the current episode. The episode that runs the agent holds each goal and passes
it to `evaluate` with the state to judge. The verdict is therefore always
measured against the goal the agent was shown. A goal that the env kept in its
own state could drift from the one the agent saw, and the success rate would
silently measure the wrong thing.

Meta-World is the one exception. Its verdict is Meta-World's own success flag,
which is part of the current state, and the goal state only feeds diagnostic
metrics.

### Evaluation without a simulator

`evaluate` needs only the state and the goal, never a running simulator. You
can therefore score stored dataset states, for example in criterion tests or in
dataloader workers, without booting a sim. Each env's success criterion is a
fixed constant, documented on its page under [docs/envs/](../envs/) and pinned
by a `TestSuccessCriterion` test, so success rates stay comparable across runs.

### One record per episode

The episode records everything that happened, including actions, frames,
metrics and success flags, and the reports read from that record. Nothing is
re-run to make a plot or a video, so the metrics and videos describe the same
trajectory that produced the success flags.

The env boundary carries no rewards, dones or infos. `step` returns only frames
and states, because the JEPA world models plan toward goals and do not use
rewards. [TBD #4](../tbd.md#4-no-rewards-on-feedback-envscorepy) records this
decision.

### Numpy at the boundary

Envs take and return numpy arrays, and torch stays on the model side. The
interface module needs only numpy, so simulator code never handles tensors.

## Batched execution

Planning runs many episodes at once through a vector env, which steps a batch
of envs in lockstep. PushT and PushObj expose a gymnasium surface and can run
the batch in subprocesses. Every other env sets `sync_only` in its config and
runs the batch in one process. The rope env batches its worlds inside a single
Isaac Lab simulator context instead. Its config sets `vector_cls` to the native
`RopeVectorAgentEnv`; the planning runner uses that class rather than creating
several scalar contexts. Native batches currently require `agent.per_sample=false`
because the per-sample adaptation protocol needs independent scalar `sub_env`
instances.

## Adding an env

A new env needs five pieces.

1. A wrapper class that implements `reset`, `step` and `evaluate`. Add the two
   samplers `sample_random_start_state` and `sample_random_goal_state` if the
   env has a random task distribution.
2. A `register_env` entry in `src/jepa_agent/envs/registration.py`.
3. A config file under `src/jepa_agent/configs/env/` that lists its
   constructor arguments.
4. A `TestSuccessCriterion` test that pins `evaluate` against dataset states.
5. A page under `docs/envs/`.

## Rendering backends

MuJoCo envs need a GL backend. This section is the single source of truth for
which one to set.

- CI (no GPU) uses `MUJOCO_GL=osmesa` with apt `libosmesa6-dev`.
- GPU nodes use `MUJOCO_GL=egl`.
