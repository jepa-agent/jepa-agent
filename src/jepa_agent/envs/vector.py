"""Vectorized envs: the batched mirror of :class:`~jepa_agent.envs.core.AgentEnv`.

:class:`VectorAgentEnv` is the contract every consumer holds (leading axis =
env index). :class:`SyncVectorAgentEnv` is the in-process implementation, used
when planning is per-sample anyway (``sub_env`` hands out single-env views) or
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
    def bind_goal(self, goal_states: np.ndarray) -> None:
        """(B, S) target states, one per member env."""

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
    def evaluate(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """(B, *, S) states -> ``{"success": (B, *), <metric>: (B, *)}`` under each
        member's bound task; ``*`` is any leading shape (none, or T for a block)."""

    @abstractmethod
    def sample_random_start_state(self, seeds: Sequence[int]) -> np.ndarray:
        """(B, S) random start states, one per member."""

    @abstractmethod
    def sample_random_goal_state(
        self, seeds: Sequence[int], start_states: np.ndarray
    ) -> np.ndarray:
        """(B, S) random goal states for the given starts, one per member."""

    @abstractmethod
    def sub_env(self, index: int) -> AgentEnv:
        """A batch-1 view of one member, for per-sample protocols."""

    @abstractmethod
    def close(self) -> None: ...


def stack_tree(results: Sequence[Any]) -> Any:
    """Stack per-env results (dicts of arrays, or arrays) along a new leading axis."""
    first = results[0]
    if isinstance(first, dict):
        return {key: np.stack([np.asarray(r[key]) for r in results]) for key in first}
    return np.stack([np.asarray(r) for r in results])


def evaluate_states(
    evaluate: Callable[[np.ndarray], EvalResult], states: np.ndarray
) -> dict[str, np.ndarray]:
    """Apply one env's criterion over ``(*, S)`` states -> ``{"success": (*), <metric>: (*)}``."""
    states = np.asarray(states)
    lead = states.shape[:-1]
    results = [evaluate(s) for s in states.reshape(-1, states.shape[-1])]
    out = {"success": np.array([r.success for r in results], dtype=bool).reshape(lead)}
    for key in results[0].metrics if results else ():
        out[key] = np.array([r.metrics[key] for r in results], dtype=np.float64).reshape(lead)
    return out


class _SubEnvView(AgentEnv):
    """Batch-1 view of one member env, for per-sample planners that point an
    episode at a single row."""

    def __init__(self, env: AgentEnv) -> None:
        self.env = env

    def bind_goal(self, goal_state: np.ndarray) -> None:
        self.env.bind_goal(goal_state)

    def reset(self, seed: int, state: np.ndarray, **params: Any) -> tuple[ObsDict, np.ndarray]:
        return self.env.reset(seed, state, **params)

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        return self.env.step(actions)

    def evaluate(self, state: np.ndarray) -> EvalResult:
        return self.env.evaluate(state)

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return self.env.sample_random_start_state(seed)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        return self.env.sample_random_goal_state(seed, start_state)

    def close(self) -> None:
        self.env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


class SyncVectorAgentEnv(VectorAgentEnv):
    """In-process vectorization over a list of ``AgentEnv`` instances."""

    def __init__(self, env_fns: Sequence[Callable[[], AgentEnv]]) -> None:
        self.envs = [fn() for fn in env_fns]

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def bind_goal(self, goal_states: np.ndarray) -> None:
        for env, goal in zip(self.envs, goal_states, strict=True):
            env.bind_goal(goal)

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

    def evaluate(self, states: np.ndarray) -> dict[str, np.ndarray]:
        return stack_tree(
            [evaluate_states(env.evaluate, s) for env, s in zip(self.envs, states, strict=True)]
        )

    def sample_random_start_state(self, seeds: Sequence[int]) -> np.ndarray:
        return np.stack(
            [env.sample_random_start_state(s) for env, s in zip(self.envs, seeds, strict=True)]
        )

    def sample_random_goal_state(
        self, seeds: Sequence[int], start_states: np.ndarray
    ) -> np.ndarray:
        return np.stack(
            [
                env.sample_random_goal_state(s, st)
                for env, s, st in zip(self.envs, seeds, start_states, strict=True)
            ]
        )

    def sub_env(self, index: int) -> AgentEnv:
        return _SubEnvView(self.envs[index])

    def close(self) -> None:
        for env in self.envs:
            env.close()
