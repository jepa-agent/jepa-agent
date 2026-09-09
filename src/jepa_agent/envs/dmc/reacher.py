"""Goal-observation wrapper for ``dm_control``'s ``reacher/hard`` task.

The native reacher target is deliberately hidden.  Planning goals in this
repository are desired observations, so a goal is an arm pose rendered from a
restorable physics state rather than the suite's independently randomized red
target.  Reward remains internal to the environment.
"""

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from jepa_agent.envs.core import BaseEnvWrapper, EvalResult, ObsDict, stack_obs_dicts
from jepa_agent.envs.dmc.spec import (
    ACTION_DIM,
    DOMAIN,
    FINGERTIP_SUCCESS_DIST,
    JOINT_SUCCESS_DIST,
    LINK_LENGTHS,
    STATE_DIM,
    TASK,
)
from jepa_agent.envs.shifts import ShiftSpec


def _wrapped_angle_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest signed elementwise angle difference ``a - b`` in radians."""
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2 * np.pi) - np.pi


def _fingertip_xy(joint_angles: np.ndarray) -> np.ndarray:
    """Planar two-link forward kinematics for the suite reacher."""
    shoulder, wrist = np.asarray(joint_angles, dtype=np.float64)
    return np.array(
        [
            LINK_LENGTHS[0] * np.cos(shoulder) + LINK_LENGTHS[1] * np.cos(shoulder + wrist),
            LINK_LENGTHS[0] * np.sin(shoulder) + LINK_LENGTHS[1] * np.sin(shoulder + wrist),
        ],
        dtype=np.float64,
    )


class DMCReacherAgentEnv(BaseEnvWrapper):
    """``AgentEnv`` for DM Control ``reacher/hard`` with visual-state goals.

    State and proprio are both ``[shoulder, wrist, shoulder_vel, wrist_vel]``.
    The native task target is transparent and target-relative observations are
    omitted, preventing a second goal signal from leaking into the model.
    """

    SUPPORTED_SHIFT_AXES: ClassVar[frozenset[str]] = frozenset({"dynamics"})

    def __init__(
        self,
        shift: ShiftSpec | None = None,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
        hide_target: bool = True,
    ) -> None:
        super().__init__(shift=shift)
        if render_size < 1:
            raise ValueError(f"render_size must be positive, got {render_size}")
        if action_repeat < 1:
            raise ValueError(f"action_repeat must be positive, got {action_repeat}")

        # Lazy suite import keeps ``import jepa_agent.envs`` free of simulator
        # dependencies when the optional envs-dmc extra is not installed.
        from dm_control import suite

        self.render_size = int(render_size)
        self.action_repeat = int(action_repeat)
        self.camera_id = camera_id
        self.hide_target = bool(hide_target)
        self.env: Any = suite.load(
            domain_name=DOMAIN,
            task_name=TASK,
            task_kwargs={"random": 0, "time_limit": float("inf")},
        )
        self._closed = False
        self._target_geom_id = int(self.env.physics.model.name2id("target", "geom"))
        self._wrist_joint_id = int(self.env.physics.model.name2id("wrist", "joint"))

        action_spec = self.env.action_spec()
        self.action_dim = int(np.prod(action_spec.shape))
        if self.action_dim != ACTION_DIM:
            raise RuntimeError(
                f"dm_control reacher/hard action width changed: expected {ACTION_DIM}, "
                f"got {self.action_dim}"
            )
        self.action_min = np.asarray(action_spec.minimum, dtype=np.float64).copy()
        self.action_max = np.asarray(action_spec.maximum, dtype=np.float64).copy()

        if self.shift.dynamics is not None:
            dynamics = self.shift.dynamics
            physics = self.env.physics
            for body in ("arm", "hand", "finger"):
                body_id = physics.model.name2id(body, "body")
                physics.model.body_mass[body_id] *= dynamics.density_scale
                physics.model.body_inertia[body_id] *= dynamics.density_scale
            physics.model.dof_damping[:] *= dynamics.damping_scale
        self._set_target_visibility()

    def _set_target_visibility(self) -> None:
        if self.hide_target:
            self.env.physics.model.geom_rgba[self._target_geom_id] = np.array([0, 0, 0, 0])

    @staticmethod
    def _validate_state(state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"dmc_reacher_hard expects state ({STATE_DIM},), got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("dmc_reacher_hard state must contain only finite values")
        return state

    def _state(self) -> np.ndarray:
        state = np.asarray(self.env.physics.get_state(), dtype=np.float64).copy()
        if state.shape != (STATE_DIM,):
            raise RuntimeError(
                f"dm_control reacher/hard physics state changed: expected ({STATE_DIM},), "
                f"got {state.shape}"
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

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed)
        wrist_lo, wrist_hi = self.env.physics.model.jnt_range[self._wrist_joint_id]

        def sample_pose() -> np.ndarray:
            return np.array(
                [
                    rng.uniform(-np.pi, np.pi),
                    rng.uniform(wrist_lo, wrist_hi),
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )

        return sample_pose(), sample_pose()

    def _prepare(self, seed: int, init_state: np.ndarray) -> tuple[ObsDict, np.ndarray]:
        state = self._validate_state(init_state)
        self.env.task.random.seed(int(seed))
        self.env.reset()
        self._set_target_visibility()
        with self.env.physics.reset_context():
            self.env.physics.set_state(state)
        restored = self._state()
        return self._obs(), restored

    def step_multiple(
        self, actions: np.ndarray
    ) -> tuple[ObsDict, np.ndarray, np.ndarray, dict[str, Any]]:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError(
                f"dmc_reacher_hard expects actions (T, {self.action_dim}), got {actions.shape}"
            )

        obses, rewards, dones, states = [], [], [], []
        for action in actions:
            total_reward = 0.0
            done = False
            for _ in range(self.action_repeat):
                time_step = self.env.step(action)
                total_reward += float(time_step.reward or 0.0)
                done = done or time_step.last()
                if done:
                    break
            obses.append(self._obs())
            rewards.append(total_reward)
            dones.append(done)
            states.append(self._state())
        return (
            stack_obs_dicts(obses),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(dones, dtype=bool),
            {"state": np.stack(states)},
        )

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        goal = self._validate_state(goal_state)
        cur = self._validate_state(cur_state)
        angle_delta = _wrapped_angle_delta(cur[:2], goal[:2])
        joint_dist = float(np.linalg.norm(angle_delta))
        fingertip_dist = float(np.linalg.norm(_fingertip_xy(cur[:2]) - _fingertip_xy(goal[:2])))
        velocity_dist = float(np.linalg.norm(cur[2:] - goal[2:]))
        state_dist = float(np.linalg.norm(np.concatenate([angle_delta, cur[2:] - goal[2:]])))
        return EvalResult(
            success=joint_dist < JOINT_SUCCESS_DIST and fingertip_dist < FINGERTIP_SUCCESS_DIST,
            metrics={
                "state_dist": state_dist,
                "joint_dist": joint_dist,
                "fingertip_dist": fingertip_dist,
                "velocity_dist": velocity_dist,
            },
        )

    def update_env(self, env_info: Mapping[str, Any]) -> None:
        if env_info:
            raise NotImplementedError(
                f"{type(self).__name__} has no per-sample parameters; got {sorted(env_info)}"
            )

    def close(self) -> None:
        if not self._closed:
            # dm_env.Environment.close() is a no-op; explicitly release the
            # dm_control render contexts before their executor shuts down.
            self.env.physics.free()
            self._closed = True
