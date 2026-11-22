"""Shared wrapper mechanics for visual-goal DM Control tasks."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from jepa_agent.envs.core import AgentEnv, ObsDict, stack_obs_dicts
from jepa_agent.envs.dmc.spec import DMCTaskSpec


def wrapped_angle_delta(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Shortest signed elementwise angle difference ``a - b`` in radians."""
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi


class DMCVisualGoalEnv(AgentEnv):
    """Common state restore, rendering, stepping, and dynamics shifts."""

    SPEC: ClassVar[DMCTaskSpec]

    def __init__(
        self,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
        density_scale: float = 1.0,
        damping_scale: float = 1.0,
    ) -> None:
        if render_size < 1:
            raise ValueError(f"render_size must be positive, got {render_size}")
        if action_repeat < 1:
            raise ValueError(f"action_repeat must be positive, got {action_repeat}")
        if density_scale <= 0:
            raise ValueError(f"density_scale must be positive, got {density_scale}")
        if damping_scale <= 0:
            raise ValueError(f"damping_scale must be positive, got {damping_scale}")

        # Lazy import keeps ``import jepa_agent.envs`` free of simulator
        # dependencies when the optional envs-dmc extra is not installed.
        from dm_control import suite

        self.render_size = int(render_size)
        self.action_repeat = int(action_repeat)
        self.camera_id = camera_id
        self.env: Any = suite.load(
            domain_name=self.SPEC.domain,
            task_name=self.SPEC.task,
            task_kwargs={"random": 0, "time_limit": float("inf")},
        )
        self.state_dim = self.SPEC.state_dim
        self._closed = False

        action_spec = self.env.action_spec()
        self.action_dim = int(np.prod(action_spec.shape))
        if self.action_dim != self.SPEC.action_dim:
            raise RuntimeError(
                f"{self.SPEC.domain}/{self.SPEC.task} action width changed: "
                f"expected {self.SPEC.action_dim}, got {self.action_dim}"
            )
        self.action_low = np.asarray(action_spec.minimum, dtype=np.float64).copy()
        self.action_high = np.asarray(action_spec.maximum, dtype=np.float64).copy()

        if density_scale != 1.0 or damping_scale != 1.0:
            physics = self.env.physics
            dynamic_bodies = np.flatnonzero(physics.model.body_mass > 0)
            physics.model.body_mass[dynamic_bodies] *= density_scale
            physics.model.body_inertia[dynamic_bodies] *= density_scale
            physics.model.dof_damping[:] *= damping_scale
        self._after_reset()

    def _after_reset(self) -> None:
        """Restore task-specific visual conventions after a suite reset."""

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"{self.SPEC.env_name} expects state ({self.state_dim},), got {state.shape}"
            )
        if not np.isfinite(state).all():
            raise ValueError(f"{self.SPEC.env_name} state must contain only finite values")
        return state

    def _state(self) -> np.ndarray:
        state = np.asarray(self.env.physics.get_state(), dtype=np.float64).copy()
        if state.shape != (self.state_dim,):
            raise RuntimeError(
                f"{self.SPEC.domain}/{self.SPEC.task} physics state changed: "
                f"expected ({self.state_dim},), got {state.shape}"
            )
        return state

    def _obs(self) -> ObsDict:
        state = self._state()
        frame = self.env.physics.render(
            height=self.render_size,
            width=self.render_size,
            camera_id=self.camera_id,
        )
        return {
            "visual": np.asarray(frame, dtype=np.uint8),
            "proprio": state.astype(np.float32),
        }

    def _sample_reset_state(self, seed: int) -> np.ndarray:
        self.env.task.random.seed(int(seed))
        self.env.reset()
        self._after_reset()
        return self._state()

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return self._sample_reset_state(seed)

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        del start_state
        return self._sample_reset_state(seed + 1)

    def reset(self, seed: int, state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        state = self._validate_state(state)
        self.env.task.random.seed(int(seed))
        self.env.reset()
        self._after_reset()
        with self.env.physics.reset_context():
            self.env.physics.set_state(state)
        restored = self._state()
        return self._obs(), restored

    def step(self, actions: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"{self.SPEC.env_name} expects actions (T, {self.action_dim}), got {actions.shape}"
            )

        obses, states = [], []
        for action in actions:
            for _ in range(self.action_repeat):
                self.env.step(action)
            obses.append(self._obs())
            states.append(self._state())
        return stack_obs_dicts(obses), np.stack(states)

    def close(self) -> None:
        if not self._closed:
            # dm_env.Environment.close() is a no-op; explicitly release render
            # contexts while dm_control's executor is still alive.
            self.env.physics.free()
            self._closed = True
