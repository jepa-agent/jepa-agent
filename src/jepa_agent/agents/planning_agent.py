"""PlannerAgent: any flat planner (a :class:`BasePlanner`, GD/CEM) driven as an agent.

The 'plan' step of the loop is this agent's ``act``: build the
:class:`Context` from the episode, replan toward the goal from it,
warm-started from the unexecuted tail of the previous plan, and execute the
first ``n_taken_fs_actions`` of the ``horizon_fs_actions`` planned. Frozen
MPC is ``PlannerAgent(gd)``; AdaJEPA is ``PlannerAgent(gd, adaptation=...)``
— the experiment arm is a constructor argument, not a class.
"""

import torch

from jepa_agent.agents.adaptation import Adaptation
from jepa_agent.agents.base import BaseAgent, Context, Goal, ObsGoal
from jepa_agent.agents.episode import EpisodeView
from jepa_agent.planning.planners.base import BasePlanner


class PlannerAgent(BaseAgent):
    """Plans from the episode-derived :class:`Context`; the planner's
    warm-start memo (the unexecuted *future*) stays private to the agent."""

    def __init__(
        self,
        planner: BasePlanner,
        n_taken_fs_actions: int,
        n_context_fs_actions: int = 0,
        reuse_actions: bool = True,
        adaptation: Adaptation | None = None,
    ) -> None:
        super().__init__(n_taken_fs_actions, adaptation=adaptation)
        if n_taken_fs_actions > planner.horizon_fs_actions:
            raise ValueError(
                f"n_taken_fs_actions={n_taken_fs_actions} exceeds planner "
                f"horizon_fs_actions={planner.horizon_fs_actions}"
            )
        self.planner = planner
        #: fs actions of history in the Context (0 = single-frame planning)
        self.n_context_fs_actions = n_context_fs_actions
        self.reuse_actions = reuse_actions
        #: debug seam (``debug_dset_init``): normalized actions seeding the
        #: FIRST replan of an episode when there is no memo; the eval layer
        #: sets it before the driver runs (``reset`` leaves it untouched)
        self.initial_warm_start: torch.Tensor | None = None
        self._goal: Goal | None = None
        self._memo: torch.Tensor | None = None
        self._replan_idx = 0

    def reset(self, goal: Goal | None) -> None:
        if not isinstance(goal, ObsGoal):
            got = "no goal" if goal is None else type(goal).__name__
            raise TypeError(f"PlannerAgent plans toward an ObsGoal, got {got}")
        self._goal = goal
        self._memo = None
        self._replan_idx = 0
        super().reset(goal)

    def act(self, view: EpisodeView) -> torch.Tensor:
        if self._goal is None:
            raise RuntimeError("PlannerAgent.act() called before reset()")
        idx = torch.as_tensor(view.episode_idx)
        # The goal was bound for the full batch at reset; the planner sees the
        # episodes in view (skipping the copy when every episode is live).
        goal = (
            self._goal
            if len(view.episode_idx) == view.batch_size
            else self._goal.select(view.episode_idx)
        )
        # The memo is the unexecuted tail of the previous plan, kept for EVERY
        # episode of the full batch and indexed by the episodes in view: replan
        # 0 sees all of them (nothing is done yet) and done is sticky, so a live
        # episode always has a memo entry from the replan before.
        warm_start: torch.Tensor | None = None
        if self._memo is not None:
            warm_start = self._memo[idx]
        elif self._replan_idx == 0 and self.initial_warm_start is not None:
            warm_start = self.initial_warm_start[idx]
        actions, _ = self.planner.plan(
            Context.from_view(view, self.n_context_fs_actions),
            goal,
            warm_start=warm_start,
            step=self._replan_idx,
        )
        actions = actions.detach()
        if self.reuse_actions:
            tail = actions[:, self.n_taken_fs_actions :]
            if self._memo is None:
                self._memo = torch.zeros(
                    view.batch_size, *tail.shape[1:], dtype=tail.dtype, device=tail.device
                )
            self._memo[idx.to(self._memo.device)] = tail.to(self._memo.device)
        self._replan_idx += 1
        return actions[:, : self.n_taken_fs_actions]
