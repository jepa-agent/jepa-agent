"""Visual-state goals for ``dm_control``'s ``cartpole/swingup`` task."""

import numpy as np

from jepa_agent.envs.core import EvalResult
from jepa_agent.envs.dmc.base import DMCVisualGoalEnv, wrapped_angle_delta
from jepa_agent.envs.dmc.spec import (
    CART_SUCCESS_DIST,
    CARTPOLE_SWINGUP,
    POLE_ANGLE_SUCCESS_DIST,
)


class DMCCartpoleAgentEnv(DMCVisualGoalEnv):
    """``cartpole/swingup`` with arbitrary cart-and-pole pose goals."""

    SPEC = CARTPOLE_SWINGUP

    def __init__(
        self,
        render_size: int = 84,
        action_repeat: int = 2,
        camera_id: int | str = 0,
        density_scale: float = 1.0,
        damping_scale: float = 1.0,
    ) -> None:
        super().__init__(
            render_size=render_size,
            action_repeat=action_repeat,
            camera_id=camera_id,
            density_scale=density_scale,
            damping_scale=damping_scale,
        )
        self._slider_joint_id = int(self.env.physics.model.name2id("slider", "joint"))

    def _sample_pose(self, rng: np.random.RandomState) -> np.ndarray:
        cart_lo, cart_hi = self.env.physics.model.jnt_range[self._slider_joint_id]
        return np.array(
            [rng.uniform(cart_lo, cart_hi), rng.uniform(-np.pi, np.pi), 0.0, 0.0],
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
