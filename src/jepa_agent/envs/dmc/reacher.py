"""Visual-state goals for ``dm_control``'s ``reacher/hard`` task."""

import numpy as np

from jepa_agent.envs.core import EvalResult
from jepa_agent.envs.dmc.base import DMCVisualGoalEnv, wrapped_angle_delta
from jepa_agent.envs.dmc.spec import (
    FINGERTIP_SUCCESS_DIST,
    JOINT_SUCCESS_DIST,
    LINK_LENGTHS,
    REACHER_HARD,
)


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


class DMCReacherAgentEnv(DMCVisualGoalEnv):
    """``reacher/hard`` with the native target hidden and arm-pose goals."""

    SPEC = REACHER_HARD

    def __init__(
        self,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
        hide_target: bool = True,
        density_scale: float = 1.0,
        damping_scale: float = 1.0,
    ) -> None:
        self.hide_target = bool(hide_target)
        self._target_geom_id = -1
        super().__init__(
            render_size=render_size,
            action_repeat=action_repeat,
            camera_id=camera_id,
            density_scale=density_scale,
            damping_scale=damping_scale,
        )
        self._wrist_joint_id = int(self.env.physics.model.name2id("wrist", "joint"))

    def _after_reset(self) -> None:
        self._target_geom_id = int(self.env.physics.model.name2id("target", "geom"))
        if self.hide_target:
            self.env.physics.model.geom_rgba[self._target_geom_id] = np.array([0, 0, 0, 0])

    def _sample_pose(self, rng: np.random.RandomState) -> np.ndarray:
        wrist_lo, wrist_hi = self.env.physics.model.jnt_range[self._wrist_joint_id]
        return np.array(
            [
                rng.uniform(-np.pi, np.pi),
                rng.uniform(wrist_lo, wrist_hi),
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )

    def sample_random_start_state(self, seed: int) -> np.ndarray:
        return self._sample_pose(np.random.RandomState(seed))

    def sample_random_goal_state(self, seed: int, start_state: np.ndarray) -> np.ndarray:
        del start_state
        rng = np.random.RandomState(seed)
        self._sample_pose(rng)  # preserve the legacy pair sampler's first draw
        return self._sample_pose(rng)

    def evaluate(self, state: np.ndarray, task: object) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal = self._validate_state(np.asarray(task))
        cur = self._validate_state(state)
        angle_delta = wrapped_angle_delta(cur[:2], goal[:2])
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
