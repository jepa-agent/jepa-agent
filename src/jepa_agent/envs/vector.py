"""Vectorized envs: the batched mirror of :class:`~jepa_agent.envs.core.AgentEnv`.

Two implementations:

- :class:`SyncVectorAgentEnv` — in-process loop. Used when planning is
  per-sample anyway (e.g. adaptive MPC), where subprocess parallelism buys
  nothing; ``sub_env(i)`` hands out single-env views.
- :class:`AsyncVectorAgentEnv` — subprocess workers via
  ``gymnasium.vector.AsyncVectorEnv``. gymnasium's ``call()`` broadcasts
  identical arguments to every worker, so each worker wraps its env in an
  index-aware shim that slices the batched arguments down to its own row.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import gymnasium
import numpy as np

from jepa_agent.envs.core import AgentEnv, Feedback, ObsDict


@runtime_checkable
class VectorAgentEnv(Protocol):
    """Batched mirror of ``AgentEnv``; leading axis = env index."""

    @property
    def num_envs(self) -> int: ...

    def sample_random_init_goal_states(
        self, seeds: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def prepare(
        self, seeds: Sequence[int], init_states: np.ndarray, goals: np.ndarray | None = None
    ) -> tuple[ObsDict, np.ndarray]: ...

    def step(self, actions: np.ndarray) -> Feedback: ...

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]: ...

    def rollout(
        self, seeds: Sequence[int], init_states: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]: ...

    def eval_state(
        self, goal_states: np.ndarray, cur_states: np.ndarray
    ) -> dict[str, np.ndarray]: ...

    def update_env(self, env_infos: Sequence[Mapping[str, Any]]) -> None: ...

    def sub_env(self, index: int) -> AgentEnv: ...

    def close(self) -> None: ...


def _stack_tree(results: Sequence[Any]) -> Any:
    """Stack a list of per-env results that are dicts or arrays."""
    first = results[0]
    if isinstance(first, dict):
        return {key: np.stack([np.asarray(r[key]) for r in results]) for key in first}
    return np.stack([np.asarray(r) for r in results])


def _stack_feedback(feedbacks: Sequence[Feedback]) -> Feedback:
    """Stack per-env step responses along a new batch axis."""
    return Feedback(
        obs=_stack_tree([fb.obs for fb in feedbacks]),
        success=np.array([fb.success for fb in feedbacks]),
    )


def _eval_states_batched(
    envs_eval: Sequence[Callable[[np.ndarray, np.ndarray], Any]],
    goal_states: np.ndarray,
    cur_states: np.ndarray,
) -> dict[str, np.ndarray]:
    """Stack per-env EvalResults into {"success": (N,), metric: (N,), ...}."""
    results = [
        fn(goal, cur) for fn, goal, cur in zip(envs_eval, goal_states, cur_states, strict=True)
    ]
    out = {"success": np.array([r.success for r in results])}
    for key in results[0].metrics:
        out[key] = np.array([r.metrics[key] for r in results])
    return out


class _SubEnvView:
    """Batch-1 view of one member env, satisfying ``AgentEnv``.

    Used by per-sample planners that temporarily point an evaluator at a single
    episode's environment.
    """

    def __init__(self, env: AgentEnv) -> None:
        self.env = env

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        return self.env.sample_random_init_goal_states(seed)

    def prepare(
        self, seed: int, init_state: np.ndarray, goal: Any = None
    ) -> tuple[ObsDict, np.ndarray]:
        return self.env.prepare(seed, init_state, goal)

    def step(self, actions: np.ndarray) -> Feedback:
        return self.env.step(actions)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        return self.env.step_multiple(actions)

    def rollout(
        self, seed: int, init_state: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        return self.env.rollout(seed, init_state, actions)

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> Any:
        return self.env.eval_state(goal_state, cur_state)

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        self.env.update_env(env_info)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


class SyncVectorAgentEnv:
    """In-process vectorization over a list of ``AgentEnv`` instances."""

    def __init__(self, env_fns: Sequence[Callable[[], AgentEnv]]) -> None:
        self.envs = [fn() for fn in env_fns]

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def sample_random_init_goal_states(self, seeds: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        pairs = [
            env.sample_random_init_goal_states(s) for env, s in zip(self.envs, seeds, strict=True)
        ]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    def prepare(
        self, seeds: Sequence[int], init_states: np.ndarray, goals: np.ndarray | None = None
    ) -> tuple[ObsDict, np.ndarray]:
        goal_rows = goals if goals is not None else [None] * len(self.envs)
        results = [
            env.prepare(s, st, g)
            for env, s, st, g in zip(self.envs, seeds, init_states, goal_rows, strict=True)
        ]
        return _stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def step(self, actions: np.ndarray) -> Feedback:
        feedbacks = [env.step(a) for env, a in zip(self.envs, actions, strict=True)]
        return _stack_feedback(feedbacks)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        results = [env.step_multiple(a) for env, a in zip(self.envs, actions, strict=True)]
        obses = _stack_tree([r[0] for r in results])
        rewards = np.stack([r[1] for r in results])
        dones = np.stack([r[2] for r in results])
        infos = _stack_tree([r[3] for r in results])
        return obses, rewards, dones, infos

    def rollout(
        self, seeds: Sequence[int], init_states: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        results = [
            env.rollout(s, st, a)
            for env, s, st, a in zip(self.envs, seeds, init_states, actions, strict=True)
        ]
        return _stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def eval_state(self, goal_states: np.ndarray, cur_states: np.ndarray) -> dict[str, np.ndarray]:
        return _eval_states_batched([env.eval_state for env in self.envs], goal_states, cur_states)

    def update_env(self, env_infos: Sequence[Mapping[str, Any]]) -> None:
        for env, info in zip(self.envs, env_infos, strict=True):
            env.update_env(info)

    def sub_env(self, index: int) -> AgentEnv:
        return _SubEnvView(self.envs[index])

    def close(self) -> None:
        for env in self.envs:
            close = getattr(env, "close", None)
            if close is not None:
                close()


class _IndexedCalls(gymnasium.Env):
    """Worker-side shim: batched args come in, this env's row goes through.

    ``AsyncVectorEnv.call`` broadcasts identical arguments to every worker;
    without this slicing every worker would run env 0's seed and actions.
    Adapts an ``AgentEnv`` (which composes its gymnasium sim rather than
    inheriting it) to the surface ``AsyncVectorEnv`` requires: the spaces come
    from the composed sim, and only the ``*_batched`` methods below are ever
    called through the worker pipe.
    """

    def __init__(self, env: AgentEnv, index: int) -> None:
        self._agent_env = env
        self._index = index
        sim: Any = getattr(env, "sim", env)
        self.observation_space = sim.observation_space
        self.action_space = sim.action_space

    def _me(self) -> Any:
        return self._agent_env

    def close(self) -> None:
        close = getattr(self._agent_env, "close", None)
        if close is not None:
            close()

    def sample_random_init_goal_states_batched(
        self, seeds: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._me().sample_random_init_goal_states(seeds[self._index])

    def prepare_batched(
        self, seeds: Sequence[int], init_states: np.ndarray, goals: np.ndarray | None = None
    ) -> tuple[ObsDict, np.ndarray]:
        goal = None if goals is None else goals[self._index]
        return self._me().prepare(seeds[self._index], init_states[self._index], goal)

    def step_batched(self, actions: np.ndarray) -> Feedback:
        return self._me().step(actions[self._index])

    def step_multiple_batched(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        return self._me().step_multiple(actions[self._index])

    def rollout_batched(
        self, seeds: Sequence[int], init_states: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        return self._me().rollout(
            seeds[self._index], init_states[self._index], actions[self._index]
        )

    def eval_state_batched(self, goal_states: np.ndarray, cur_states: np.ndarray) -> Any:
        return self._me().eval_state(goal_states[self._index], cur_states[self._index])

    def update_env_batched(self, env_infos: Sequence[Mapping[str, Any]]) -> None:
        self._me().update_env(env_infos[self._index])


class AsyncVectorAgentEnv:
    """Subprocess vectorization built on ``gymnasium.vector.AsyncVectorEnv``.

    ``env_fns`` must build ``AgentEnv``s whose composed sim exposes gymnasium
    spaces (e.g. :class:`PushTAgentEnv`). Batched protocols roll out all
    episodes concurrently through this class. ``sub_env`` is not supported —
    the per-sample protocol should use :class:`SyncVectorAgentEnv`.
    """

    def __init__(self, env_fns: Sequence[Callable[[], Any]]) -> None:
        def make_indexed(fn: Callable[[], Any], index: int) -> Callable[[], gymnasium.Env]:
            return lambda: _IndexedCalls(fn(), index)

        self._venv = gymnasium.vector.AsyncVectorEnv(
            [make_indexed(fn, i) for i, fn in enumerate(env_fns)],
            shared_memory=False,
        )

    @property
    def num_envs(self) -> int:
        return int(self._venv.num_envs)

    def _call(self, name: str, *args: Any) -> list[Any]:
        return list(self._venv.call(name, *args))

    def sample_random_init_goal_states(self, seeds: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        pairs = self._call("sample_random_init_goal_states_batched", list(seeds))
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    def prepare(
        self, seeds: Sequence[int], init_states: np.ndarray, goals: np.ndarray | None = None
    ) -> tuple[ObsDict, np.ndarray]:
        results = self._call("prepare_batched", list(seeds), init_states, goals)
        return _stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def step(self, actions: np.ndarray) -> Feedback:
        feedbacks = self._call("step_batched", actions)
        return _stack_feedback(feedbacks)

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        results = self._call("step_multiple_batched", actions)
        obses = _stack_tree([r[0] for r in results])
        rewards = np.stack([r[1] for r in results])
        dones = np.stack([r[2] for r in results])
        infos = _stack_tree([r[3] for r in results])
        return obses, rewards, dones, infos

    def rollout(
        self, seeds: Sequence[int], init_states: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        results = self._call("rollout_batched", list(seeds), init_states, actions)
        return _stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def eval_state(self, goal_states: np.ndarray, cur_states: np.ndarray) -> dict[str, np.ndarray]:
        results = self._call("eval_state_batched", goal_states, cur_states)
        out = {"success": np.array([r.success for r in results])}
        for key in results[0].metrics:
            out[key] = np.array([r.metrics[key] for r in results])
        return out

    def update_env(self, env_infos: Sequence[Mapping[str, Any]]) -> None:
        self._call("update_env_batched", list(env_infos))

    def sub_env(self, index: int) -> AgentEnv:
        raise NotImplementedError(
            "AsyncVectorAgentEnv cannot hand out per-sample views across process "
            "boundaries; use SyncVectorAgentEnv for per-sample planners."
        )

    def close(self) -> None:
        self._venv.close()
