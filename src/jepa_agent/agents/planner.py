"""PlannerAgent: any flat planner (GD/CEM) driven as an agent.

The 'plan' step of the loop is this agent's ``act``: replan toward the goal
observation from the episode's latest observation, warm-started from the
unexecuted tail of the previous plan, and execute the first
``n_taken_fs_actions`` of the ``horizon_fs_actions`` planned. Frozen MPC is
``PlannerAgent(gd)``; AdaJEPA is
``PlannerAgent(gd, adaptation=...)`` — the experiment arm is a constructor
argument, not a class.
"""

from typing import Protocol, runtime_checkable

import numpy as np
import torch

from jepa_agent.agents.adaptation import Adaptation
from jepa_agent.agents.base import BaseAgent, Goal, ObsGoal
from jepa_agent.agents.episode import BatchEpisode
from jepa_agent.envs.core import ObsDict


@runtime_checkable
class PlannerLike(Protocol):
    """The planner surface this agent needs (GD/CEM satisfy it)."""

    @property
    def horizon_fs_actions(self) -> int | None:
        """How far one plan imagines, in frameskip actions."""
        ...

    def plan(
        self,
        obs_0: ObsDict,
        obs_g: ObsDict,
        actions: torch.Tensor | None = None,
        step: int | None = None,  # 0-based replan index (staged objectives use it)
    ) -> tuple[torch.Tensor, np.ndarray]: ...


class PlannerAgent(BaseAgent):
    """Reads only ``episode.last_obs``; history stays with the planner's own
    warm-start memo (the unexecuted *future*, not the past)."""

    def __init__(
        self,
        planner: PlannerLike,
        n_taken_fs_actions: int,
        reuse_actions: bool = True,
        adaptation: Adaptation | None = None,
    ) -> None:
        super().__init__(n_taken_fs_actions, adaptation=adaptation)
        horizon = getattr(planner, "horizon_fs_actions", None)
        if horizon is not None and n_taken_fs_actions > horizon:
            raise ValueError(
                f"n_taken_fs_actions={n_taken_fs_actions} exceeds planner "
                f"horizon_fs_actions={horizon}"
            )
        self.planner = planner
        self.reuse_actions = reuse_actions
        self._obs_g: ObsDict | None = None
        self._memo: torch.Tensor | None = None
        self._replan_idx = 0

    def reset(self, goal: Goal) -> None:
        if not isinstance(goal, ObsGoal):
            raise TypeError(f"PlannerAgent plans toward ObsGoal, got {type(goal).__name__}")
        self._obs_g = goal.obs
        self._memo = None
        self._replan_idx = 0
        super().reset(goal)

    def act(self, episode: BatchEpisode) -> torch.Tensor:
        if self._obs_g is None:
            raise RuntimeError("PlannerAgent.act() called before reset()")
        actions, _ = self.planner.plan(
            obs_0=episode.last_obs,
            obs_g=self._obs_g,
            actions=self._memo,
            step=self._replan_idx,
        )
        actions = actions.detach()
        self._memo = actions[:, self.n_taken_fs_actions :] if self.reuse_actions else None
        self._replan_idx += 1
        return actions[:, : self.n_taken_fs_actions]
