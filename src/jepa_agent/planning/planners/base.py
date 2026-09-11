"""Planner base class: the shared surface of the flat optimizers.

A flat planner is a pure optimizer over one plan (docs/design/agents.md,
"Context and goals"): it holds the world model (with its preprocessor), the
objective, and the :class:`~jepa_agent.agents.action_space.ActionSpaceSpec` — no
loop, no env, no evaluator. Env feedback reaches a planner only through the
:class:`~jepa_agent.agents.base.Context` the agent builds; actions are
evaluated in the env by the eval layer, once per episode.
"""

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.agents.base import Context, Goal, ObsGoal
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.core import ObsDict
from jepa_agent.planning.objectives import ObjectiveFn


@runtime_checkable
class RunLogger(Protocol):
    """The slice of a wandb run object planners use; satisfied by ``wandb.Run``."""

    def log(self, data: dict[str, Any], /) -> None: ...


class NullRun:
    """No-op stand-in when wandb logging is disabled."""

    def log(self, data: dict[str, Any], **kwargs: Any) -> None:
        pass


class BasePlanner(ABC):
    """Freezes the world model and holds what every flat planner needs."""

    horizon_fs_actions: int
    """How far one plan imagines, in frameskip actions; concrete planners set it."""

    def __init__(
        self,
        wm: Any,  # structurally a JEPAWorldModel (rollout/encode_obs/...); dummies allowed in tests
        objective_fn: ObjectiveFn,
        preprocessor: Preprocessor,
        spec: ActionSpaceSpec,
        wandb_run: RunLogger | None = None,
    ) -> None:
        self.wm = wm
        self.wm.eval()
        for param in self.wm.parameters():
            param.requires_grad = False
        self.objective_fn = objective_fn
        self.preprocessor = preprocessor
        self.spec = spec
        self.action_dim = spec.action_dim
        self.device = next(wm.parameters()).device
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        self.logging_prefix = "plan_0"
        #: appended to per-replan log names — the per-sample protocol sets "_s<i>"
        self.logging_suffix = ""

    def _begin_plan(self, step: int | None) -> None:
        """Per-replan log naming: ``plan_<step><suffix>``."""
        self.logging_prefix = f"plan_{step}{self.logging_suffix}"

    def _context_obs(self, context: Context) -> ObsDict:
        """``k = 0`` today: flat planners condition on the single latest frame.
        Multi-frame conditioning needs the ``k > 0`` multi-frame ``wm.rollout``
        seeding (a follow-up PR)."""
        num_frames = next(iter(context.obs.values())).shape[1]
        if num_frames != 1:
            raise ValueError(
                f"{type(self).__name__} conditions on a single frame (k = 0), "
                f"got a {num_frames}-frame context"
            )
        return context.obs

    def _goal_obs(self, goal: Goal) -> ObsDict:
        if not isinstance(goal, ObsGoal):
            raise TypeError(
                f"{type(self).__name__} plans toward ObsGoal, got {type(goal).__name__}"
            )
        return goal.obs

    @abstractmethod
    def plan(
        self,
        context: Context,
        goal: Goal,
        warm_start: torch.Tensor | None = None,
        step: int | None = None,  # 0-based replan index (staged objectives use it)
    ) -> tuple[torch.Tensor, np.ndarray]:
        """One replan from ``context`` toward ``goal``, optionally warm-started
        from the unexecuted tail of the previous plan.

        Returns (actions ``(B, horizon_fs_actions, action_dim)``, per-sample
        fs actions until success — always ``np.inf`` for flat planners, which
        never observe the env).
        """
