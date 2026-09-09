"""Visual-state goals for ``dm_control``'s ``cartpole/swingup`` task."""

import numpy as np

from jepa_agent.envs.core import EvalResult
from jepa_agent.envs.dmc.base import DMCVisualGoalEnv, wrapped_angle_delta
from jepa_agent.envs.dmc.spec import (
    CART_SUCCESS_DIST,
    CARTPOLE_SWINGUP,
    POLE_ANGLE_SUCCESS_DIST,
)
from jepa_agent.envs.shifts import ShiftSpec


class DMCCartpoleAgentEnv(DMCVisualGoalEnv):
    """``cartpole/swingup`` with arbitrary cart-and-pole pose goals."""

    SPEC = CARTPOLE_SWINGUP

    def __init__(
        self,
        shift: ShiftSpec | None = None,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
    ) -> None:
        super().__init__(
            shift=shift,
            render_size=render_size,
            action_repeat=action_repeat,
            camera_id=camera_id,
        )
        self._slider_joint_id = int(self.env.physics.model.name2id("slider", "joint"))

    def sample_random_init_goal_states(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(seed)
        cart_lo, cart_hi = self.env.physics.model.jnt_range[self._slider_joint_id]

        def sample_pose() -> np.ndarray:
            return np.array(
                [rng.uniform(cart_lo, cart_hi), rng.uniform(-np.pi, np.pi), 0.0, 0.0],
                dtype=np.float64,
            )

        return sample_pose(), sample_pose()

    def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> EvalResult:
        goal = self._validate_state(goal_state)
        cur = self._validate_state(cur_state)
        cart_dist = float(abs(cur[0] - goal[0]))
        pole_angle_dist = float(abs(wrapped_angle_delta(cur[1], goal[1])))
        velocity_dist = float(np.linalg.norm(cur[2:] - goal[2:]))
        state_dist = float(
            np.linalg.norm([cur[0] - goal[0], pole_angle_dist, *(cur[2:] - goal[2:])])
        )
        return EvalResult(
            success=(cart_dist < CART_SUCCESS_DIST and pole_angle_dist < POLE_ANGLE_SUCCESS_DIST),
            metrics={
                "state_dist": state_dist,
                "cart_dist": cart_dist,
                "pole_angle_dist": pole_angle_dist,
                "velocity_dist": velocity_dist,
            },
        )
