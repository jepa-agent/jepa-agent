"""PlannerAgent: any flat planner (GD/CEM) driven as an agent.

The 'plan' step of the loop is this agent's ``act``: replan toward the goal
observation, warm-started from the unexecuted tail of the previous plan, and
execute the first ``chunk_len`` actions. Frozen MPC is ``PlannerAgent(gd)``;
AdaJEPA is ``PlannerAgent(gd, adaptation=...)`` — the experiment arm is a
constructor argument, not a class.
"""

from typing import Any

import torch

from jepa_agent.agents.adaptation import Adaptation
from jepa_agent.agents.base import BaseAgent, Goal, ObsGoal
from jepa_agent.envs.core import ObsDict


class PlannerAgent(BaseAgent):
    def __init__(
        self,
        planner: Any,  # a flat planner: plan(obs_0, obs_g, actions=None, step=None)
        chunk_len: int,
        reuse_actions: bool = True,
        adaptation: Adaptation | None = None,
        max_chunks: int | None = None,
    ) -> None:
        super().__init__(chunk_len, adaptation=adaptation, max_chunks=max_chunks)
        horizon = getattr(planner, "horizon", None)
        if horizon is not None and chunk_len > horizon:
            raise ValueError(f"chunk_len={chunk_len} exceeds planner horizon={horizon}")
        self.planner = planner
        self.reuse_actions = reuse_actions
        self._obs_g: ObsDict | None = None
        self._memo: torch.Tensor | None = None
        self._step = 0

    def reset(self, goal: Goal) -> None:
        if not isinstance(goal, ObsGoal):
            raise TypeError(f"PlannerAgent plans toward ObsGoal, got {type(goal).__name__}")
        self._obs_g = goal.obs
        self._memo = None
        self._step = 0
        super().reset(goal)

    def act(self, obs: ObsDict) -> torch.Tensor:
        if self._obs_g is None:
            raise RuntimeError("PlannerAgent.act() called before reset()")
        self.planner.logging_prefix = f"plan_{self._step}"
        actions, _ = self.planner.plan(
            obs_0=obs,
            obs_g=self._obs_g,
            actions=self._memo,
            step=self._step,
        )
        actions = actions.detach()
        self._memo = actions[:, self.chunk_len :] if self.reuse_actions else None
        self._step += 1
        return actions[:, : self.chunk_len]
