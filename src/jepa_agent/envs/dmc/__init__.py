"""DeepMind Control Suite environments."""

from jepa_agent.envs.dmc.ball_in_cup import DMCBallInCupAgentEnv
from jepa_agent.envs.dmc.cartpole import DMCCartpoleAgentEnv
from jepa_agent.envs.dmc.reacher import DMCReacherAgentEnv

__all__ = ["DMCBallInCupAgentEnv", "DMCCartpoleAgentEnv", "DMCReacherAgentEnv"]
