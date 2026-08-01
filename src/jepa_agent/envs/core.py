"""Core environment interface: the contract between planners/evaluators and envs.

This formalizes the duck-typed wrapper interface shared by the adajepa/DINO-WM
lineage of environments without changing its shape. Design rationale and porting
notes: docs/design/envs.md.

Boundary rule: numpy in, numpy out — torch tensors never cross the env boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

ObsDict = dict[str, np.ndarray]
"""Observation dict (e.g. {"visual": ..., "proprio": ...}). Single-frame when returned
by ``prepare``; stacked along a leading time axis in trajectories."""


@dataclass(frozen=True)
class EvalResult:
    """Outcome of comparing a current state against a goal state."""

    success: bool
    metrics: dict[str, float]


@dataclass(frozen=True)
class ShapeShift:
    """Object-shape shift (PushT block: "T", "I", "L", "Z", "square", "small_tee")."""

    shape: str


@dataclass(frozen=True)
class VisualShift:
    """Appearance shift: named colors and/or an image corruption ("blur", "snp1", ...)."""

    color: str | None = None
    agent_color: str | None = None
    goal_color: str | None = None
    corruption: str | None = None


@dataclass(frozen=True)
class DynamicsShift:
    """Physics shift, consumed at MJCF build time (geom density, joint damping)."""

    density_scale: float = 1.0
    damping_scale: float = 1.0


@dataclass(frozen=True)
class LayoutShift:
    """Per-episode maze layout, as a maze-spec string of the D4RL grid dialect."""

    maze_spec: str


@dataclass(frozen=True)
class ShiftSpec:
    """Typed bundle of the four distribution-shift axes; ``None`` means unshifted.

    Replaces adajepa's stringly ``++env_kwargs_override`` dicts. Envs declare the
    axes they support (``BaseEnvWrapper.SUPPORTED_SHIFT_AXES``) and constructing an
    env with an unsupported axis raises immediately.
    """

    shape: ShapeShift | None = None
    visual: VisualShift | None = None
    dynamics: DynamicsShift | None = None
    layout: LayoutShift | None = None

    @property
    def axes(self) -> tuple[str, ...]:
        """Names of the axes that are set on this spec."""
        return tuple(
            name
            for name in ("shape", "visual", "dynamics", "layout")
            if getattr(self, name) is not None
        )


@runtime_checkable
class AgentEnv(Protocol):
    """Structural interface every evaluation environment satisfies.

    External implementations (e.g. a future real-robot interface) only need these
    six methods; in-repo envs get most of them from :class:`BaseEnvWrapper`.
    """

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return a random (init_state, goal_state) pair for episode construction."""
        ...

    def prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        """Reset to a controlled state; return the initial (obs, state)."""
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

    Numpy-only port of adajepa's ``aggregate_dct``; keys are taken from the first
    dict and must be present in all of them.
    """
    if not dcts:
        raise ValueError("cannot stack an empty sequence of obs dicts")
    return {key: np.stack([np.asarray(dct[key]) for dct in dcts]) for key in dcts[0]}


class BaseEnvWrapper(ABC):
    """Shared implementation for in-repo envs satisfying :class:`AgentEnv`.

    Centralizes what adajepa duplicated across every wrapper: shift validation,
    ``rollout`` composition, and initial-frame prepending.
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

    @abstractmethod
    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]: ...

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
