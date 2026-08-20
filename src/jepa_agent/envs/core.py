"""Core environment interface: the contract between planners/evaluators and envs.

Design rationale and porting notes: docs/design/envs.md.

Boundary rule: numpy in, numpy out — torch tensors never cross the env boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from jepa_agent.envs.shifts import ShiftSpec

ObsDict = dict[str, np.ndarray]
"""Observation dict (e.g. {"visual": ..., "proprio": ...}). Single-frame when returned
by ``prepare``; stacked along a leading time axis in trajectories."""


@dataclass(frozen=True)
class EvalResult:
    """Outcome of comparing a current state against a goal state."""

    success: bool
    metrics: dict[str, float]


@dataclass
class Feedback:
    """The env's response to one :meth:`AgentEnv.step` call.

    Agent-visible (it feeds the agent's ``adapt`` and the episode record), so
    only agent-legitimate signals may ride on it: sensor obs channels, the
    task's ``success`` verdict, and — should a protocol ever grant them —
    rewards. States and infos NEVER; ``step`` exists to strip them.
    """

    obs: ObsDict
    """Env-stride frames for the executed actions: ``T + 1`` frames per key for
    ``T`` env actions, INCLUDING the frame acted on (the env caches its last
    frame across ``step`` calls; ``prepare`` seeds the cache)."""

    success: bool | np.ndarray
    """Verdict against the goal bound at ``prepare``, checked at EVERY state
    of the block: first reach counts even if the block passes through the
    goal region and leaves again (block-end-only scoring would silently turn
    the criterion into reach-and-stay-until-block-end, and disagree with any
    per-frame re-scoring of the closing ``env.rollout`` on WHICH episodes
    succeeded). The episode owns stickiness across blocks. Always ``False``
    when no goal is bound (goal-free episodes run to their budget)."""


@runtime_checkable
class AgentEnv(Protocol):
    """Structural interface every evaluation environment satisfies.

    The env is world + task: it holds the sim, defines the task distribution
    (``sample_random_init_goal_states``), and owns success end to end — the
    criterion (``eval_state``, a pure function) and its episode-time
    evaluation against the env's own live state (``step``). External
    implementations (e.g. a future real-robot interface) only need these
    methods; in-repo envs get most of them from :class:`BaseEnvWrapper`.
    """

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return a random (init_state, goal_state) pair for episode construction."""
        ...

    def prepare(
        self, seed: int, init_state: np.ndarray, goal: Any = None
    ) -> tuple[ObsDict, np.ndarray]:
        """Define the episode: reset to a controlled state, bind the goal, and
        return the initial (obs, state). ``goal`` is format-open — a privileged
        state vector for state-predicate envs, an instruction or image for
        future task envs; each env accepts what it can score (``TypeError``
        otherwise). ``None`` is legal: the episode runs goal-free."""
        ...

    def step(self, actions: np.ndarray) -> Feedback:
        """Execute actions (T, action_dim) INCREMENTALLY, continuing from the
        current sim state; return the env's :class:`Feedback` (obs frames incl.
        the acted-on one + the success verdict). States never leave the env."""
        ...

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute actions (T, action_dim); return (obses, rewards, dones, infos),
        each stacked along a leading time axis."""
        ...

    def rollout(
        self, seed: int, init_state: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        """prepare + step_multiple; return (obses, states) of length T+1 including
        the initial frame."""
        ...

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        """Compare a state against the goal."""
        ...

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        """Mutate env parameters mid-run (test-time shift injection)."""
        ...


def stack_obs_dicts(dcts: Sequence[Mapping[str, np.ndarray]]) -> ObsDict:
    """Stack per-step obs dicts into one dict of (T, ...) arrays.

    Keys are taken from the first dict and must be present in all of them.
    """
    if not dcts:
        raise ValueError("cannot stack an empty sequence of obs dicts")
    return {key: np.stack([np.asarray(dct[key]) for dct in dcts]) for key in dcts[0]}


class BaseEnvWrapper(ABC):
    """Shared implementation for in-repo envs satisfying :class:`AgentEnv`.

    Centralizes shift validation, episode definition (goal binding + the
    step-frame cache), incremental ``step``, ``rollout`` composition, and
    initial-frame prepending.
    """

    SUPPORTED_SHIFT_AXES: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, shift: ShiftSpec | None = None) -> None:
        shift = shift if shift is not None else ShiftSpec()
        unsupported = set(shift.axes) - self.SUPPORTED_SHIFT_AXES
        if unsupported:
            raise ValueError(
                f"{type(self).__name__} does not support shift axes {sorted(unsupported)}; "
                f"supported: {sorted(self.SUPPORTED_SHIFT_AXES) or 'none'}"
            )
        self.shift = shift
        self._goal: Any = None
        self._last_frame: ObsDict | None = None

    @abstractmethod
    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]: ...

    def prepare(
        self, seed: int, init_state: np.ndarray, goal: Any = None
    ) -> tuple[ObsDict, np.ndarray]:
        """Define the episode: bind the goal, reset the sim, seed the step cache."""
        self._goal = self._validate_goal(goal)
        obs, state = self._prepare(seed, init_state)
        self._last_frame = {key: np.asarray(value) for key, value in obs.items()}
        return obs, state

    def _validate_goal(self, goal: Any) -> Any:
        """Accept the goal formats this env can score; state vectors by default."""
        if goal is None or isinstance(goal, np.ndarray):
            return goal
        raise TypeError(f"{type(self).__name__} cannot score goal format {type(goal).__name__}")

    @abstractmethod
    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        """Reset the sim to a controlled state; return the initial (obs, state)."""

    def step(self, actions: np.ndarray) -> Feedback:
        """Step incrementally from the current sim state; states/rewards/infos
        never leave the env — only frames and the success verdict do. Success
        is checked at EVERY state in the block (a reach-then-leave inside a
        block still counts), so it agrees with any per-frame re-scoring of an
        ``env.rollout`` re-simulation — one source of truth. Note: the legacy
        replay eval scored block ends only, so on pass-through cases this can
        flip a legacy failure into a success (a known, intended boundary
        difference for the migration parity gates)."""
        if self._last_frame is None:
            raise RuntimeError(f"{type(self).__name__}.step() called before prepare()")
        obses, _rewards, _dones, infos = self.step_multiple(actions)
        states = np.asarray(infos["state"])
        stacked = {
            key: np.concatenate([self._last_frame[key][None], np.asarray(value)], axis=0)
            for key, value in obses.items()
        }
        self._last_frame = {key: value[-1] for key, value in stacked.items()}
        success = self._goal is not None and any(
            self.eval_state(self._goal, state).success for state in states
        )
        return Feedback(obs=stacked, success=success)

    @abstractmethod
    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]: ...

    @abstractmethod
    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult: ...

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support mid-run updates; override update_env to opt in"
        )

    def rollout(
        self, seed: int, init_state: np.ndarray, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray]:
        """Roll out ``actions`` from ``init_state``; returns T+1 frames (initial
        frame prepended), with states read from ``infos["state"]``."""
        obs_0, state_0 = self.prepare(seed, init_state)
        obses, _rewards, _dones, infos = self.step_multiple(actions)
        stacked = {
            key: np.vstack([np.expand_dims(obs_0[key], 0), value]) for key, value in obses.items()
        }
        states = np.vstack([np.expand_dims(state_0, 0), np.asarray(infos["state"])])
        return stacked, states
