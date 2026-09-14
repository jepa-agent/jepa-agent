"""Visual-state goals for ``dm_control``'s ``ball_in_cup/catch`` task."""

import numpy as np

from jepa_agent.envs.core import EvalResult
from jepa_agent.envs.dmc.base import DMCVisualGoalEnv
from jepa_agent.envs.dmc.spec import BALL_IN_CUP_CATCH, BALL_SUCCESS_DIST, CUP_SUCCESS_DIST


class DMCBallInCupAgentEnv(DMCVisualGoalEnv):
    """``ball_in_cup/catch`` with arbitrary cup-and-ball position goals."""

    SPEC = BALL_IN_CUP_CATCH

    def evaluate(self, state: np.ndarray, task: object) -> EvalResult:
        if task is None:
            raise TypeError(f"{type(self).__name__}.evaluate() judges a goal state; got None")
        goal = self._validate_state(np.asarray(task))
        cur = self._validate_state(state)
        cup_delta = cur[:2] - goal[:2]
        ball_delta = cur[2:4] - goal[2:4]
        cup_dist = float(np.linalg.norm(cup_delta))
        ball_dist = float(np.linalg.norm(ball_delta))
        relative_ball_dist = float(np.linalg.norm((cur[2:4] - cur[:2]) - (goal[2:4] - goal[:2])))
        velocity_dist = float(np.linalg.norm(cur[4:] - goal[4:]))
        state_dist = float(np.linalg.norm(cur - goal))
        return EvalResult(
            success=cup_dist < CUP_SUCCESS_DIST and ball_dist < BALL_SUCCESS_DIST,
            metrics={
                "state_dist": state_dist,
                "cup_dist": cup_dist,
                "ball_dist": ball_dist,
                "relative_ball_dist": relative_ball_dist,
                "velocity_dist": velocity_dist,
            },
        )
