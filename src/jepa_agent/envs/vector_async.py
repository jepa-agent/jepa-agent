"""Subprocess vectorization over ``gymnasium.vector.AsyncVectorEnv``.

gymnasium's ``call()`` broadcasts identical arguments to every worker, so each
worker wraps its env in an index-aware shim that slices the batched
seeds/states/actions down to its own row. This shim is correctness-critical —
without it every worker would run env 0's episode — and is guarded by the
Async == Sync equivalence test. Kept apart from :mod:`jepa_agent.envs.vector`
because it needs gymnasium, which only the env extras install.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium
import numpy as np

from jepa_agent.envs.core import AgentEnv, ObsDict
from jepa_agent.envs.vector import VectorAgentEnv, evaluate_states, stack_tree


class _IndexedCalls(gymnasium.Env):
    """Worker-side shim: batched args come in, this env's row goes through.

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

    def close(self) -> None:
        self._agent_env.close()

    def reset_batched(
        self,
        seeds: Sequence[int],
        states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[ObsDict, np.ndarray]:
        mine = {} if params is None else params[self._index]
        return self._agent_env.reset(seeds[self._index], states[self._index], **mine)

    def step_batched(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        return self._agent_env.step(actions[self._index])

    def evaluate_batched(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        return evaluate_states(self._agent_env.evaluate, states[self._index], tasks[self._index])

    def sample_random_start_state_batched(
        self, seeds: Sequence[int], params: Sequence[Mapping[str, Any]] | None
    ) -> np.ndarray:
        mine = {} if params is None else params[self._index]
        return self._agent_env.sample_random_start_state(seeds[self._index], **mine)

    def sample_random_goal_state_batched(
        self,
        seeds: Sequence[int],
        start_states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None,
    ) -> np.ndarray:
        mine = {} if params is None else params[self._index]
        return self._agent_env.sample_random_goal_state(
            seeds[self._index], start_states[self._index], **mine
        )


class AsyncVectorAgentEnv(VectorAgentEnv):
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

    def reset(
        self,
        seeds: Sequence[int],
        states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        per_env = None if params is None else [dict(p) for p in params]
        results = self._call("reset_batched", list(seeds), states, per_env)
        return stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        results = self._call("step_batched", actions)
        return stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def evaluate(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        return stack_tree(self._call("evaluate_batched", np.asarray(states), list(tasks)))

    def sample_random_start_state(
        self, seeds: Sequence[int], params: Sequence[Mapping[str, Any]] | None = None
    ) -> np.ndarray:
        if len(seeds) != self.num_envs or (params is not None and len(params) != self.num_envs):
            raise ValueError("Sampling needs one seed and params mapping per environment")
        return np.stack(self._call("sample_random_start_state_batched", list(seeds), params))

    def sample_random_goal_state(
        self,
        seeds: Sequence[int],
        start_states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        if (
            len(seeds) != self.num_envs
            or len(start_states) != self.num_envs
            or (params is not None and len(params) != self.num_envs)
        ):
            raise ValueError("Sampling needs one seed, start, and params mapping per environment")
        return np.stack(
            self._call(
                "sample_random_goal_state_batched", list(seeds), np.asarray(start_states), params
            )
        )

    def sub_env(self, index: int) -> AgentEnv:
        raise NotImplementedError(
            "AsyncVectorAgentEnv cannot hand out member envs across process "
            "boundaries; use SyncVectorAgentEnv for per-sample planners."
        )

    def close(self) -> None:
        self._venv.close()
