"""Vectorized envs: the batched mirror of :class:`~jepa_agent.envs.core.AgentEnv`.

:class:`VectorAgentEnv` is the contract every consumer holds (leading axis =
env index). :class:`SyncVectorAgentEnv` is the in-process implementation, used
when planning is per-sample anyway (``sub_env`` hands out the member envs) or
the env has no gymnasium surface. The subprocess implementation lives in
:mod:`jepa_agent.envs.vector_async` so this module needs no gymnasium.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from jepa_agent.envs.core import AgentEnv, EvalResult, ObsDict


class VectorAgentEnv(ABC):
    """Batched mirror of :class:`AgentEnv`; leading axis = env index."""

    @property
    @abstractmethod
    def num_envs(self) -> int: ...

    @abstractmethod
    def reset(
        self,
        seeds: Sequence[int],
        states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        """Restore every member, each under its own ``params`` mapping (default:
        none); return (obs (B, ...), states (B, S))."""

    @abstractmethod
    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        """(B, T, A) actions -> (obses (B, T, ...), states (B, T, S))."""

    @abstractmethod
    def evaluate(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        """(B, *, S) states and one task per member -> ``{"success": (B, *),
        <metric>: (B, *)}``; ``*`` is any leading shape (none, or T for a block)."""

    def measure(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        """(B, *, S) states and one task per member -> ``{<measure>: (B, *)}`` in
        the members' own units (:meth:`AgentEnv.measure`); raises when the
        members have none."""
        raise NotImplementedError(f"{type(self).__name__} has no measures")

    @abstractmethod
    def sample_random_start_state(
        self, seeds: Sequence[int], params: Sequence[Mapping[str, Any]] | None = None
    ) -> np.ndarray:
        """(B, S) random start states, one per member, under each member's
        per-episode params (the knobs ``reset`` takes)."""

    @abstractmethod
    def sample_random_goal_state(
        self,
        seeds: Sequence[int],
        start_states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        """(B, S) random goal states for the given starts, one per member, under
        each member's per-episode params."""

    @abstractmethod
    def sub_env(self, index: int) -> AgentEnv:
        """One member env, for per-sample protocols (batch-1 episodes over it)."""

    @abstractmethod
    def close(self) -> None: ...


def stack_tree(results: Sequence[Any]) -> Any:
    """Stack per-env results (dicts of arrays, or arrays) along a new leading axis."""
    first = results[0]
    if isinstance(first, dict):
        return {key: np.stack([np.asarray(r[key]) for r in results]) for key in first}
    return np.stack([np.asarray(r) for r in results])


def evaluate_states(
    evaluate: Callable[[np.ndarray, Any], EvalResult], states: np.ndarray, task: Any
) -> dict[str, np.ndarray]:
    """Apply one env's criterion over ``(*, S)`` states under one task ->
    ``{"success": (*), <metric>: (*)}``."""
    states = np.asarray(states)
    lead = states.shape[:-1]
    results = [evaluate(s, task) for s in states.reshape(-1, states.shape[-1])]
    out = {"success": np.array([r.success for r in results], dtype=bool).reshape(lead)}
    for key in results[0].metrics if results else ():
        out[key] = np.array([r.metrics[key] for r in results], dtype=np.float64).reshape(lead)
    return out


class SyncVectorAgentEnv(VectorAgentEnv):
    """In-process vectorization over a list of ``AgentEnv`` instances."""

    def __init__(self, env_fns: Sequence[Callable[[], AgentEnv]]) -> None:
        self.envs = [fn() for fn in env_fns]

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def reset(
        self,
        seeds: Sequence[int],
        states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[ObsDict, np.ndarray]:
        per_env = params if params is not None else [{}] * len(self.envs)
        results = [
            env.reset(s, st, **p)
            for env, s, st, p in zip(self.envs, seeds, states, per_env, strict=True)
        ]
        return stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        results = [env.step(a) for env, a in zip(self.envs, actions, strict=True)]
        return stack_tree([r[0] for r in results]), np.stack([r[1] for r in results])

    def evaluate(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        return stack_tree(
            [
                evaluate_states(env.evaluate, s, t)
                for env, s, t in zip(self.envs, states, tasks, strict=True)
            ]
        )

    def measure(
        self, states: np.ndarray, tasks: Sequence[Any] | np.ndarray
    ) -> dict[str, np.ndarray]:
        return stack_tree(
            [env.measure(s, t) for env, s, t in zip(self.envs, states, tasks, strict=True)]
        )

    def sample_random_start_state(
        self, seeds: Sequence[int], params: Sequence[Mapping[str, Any]] | None = None
    ) -> np.ndarray:
        per_env = params if params is not None else [{}] * self.num_envs
        return np.stack(
            [
                env.sample_random_start_state(s, **p)
                for env, s, p in zip(self.envs, seeds, per_env, strict=True)
            ]
        )

    def sample_random_goal_state(
        self,
        seeds: Sequence[int],
        start_states: np.ndarray,
        params: Sequence[Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        per_env = params if params is not None else [{}] * self.num_envs
        return np.stack(
            [
                env.sample_random_goal_state(s, st, **p)
                for env, s, st, p in zip(self.envs, seeds, start_states, per_env, strict=True)
            ]
        )

    def sub_env(self, index: int) -> AgentEnv:
        return self.envs[index]

    def close(self) -> None:
        for env in self.envs:
            env.close()
