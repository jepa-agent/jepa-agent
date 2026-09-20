"""Planner base class: the shared surface of the flat optimizers.

A flat planner is a pure optimizer over one plan (docs/design/agents.md,
"Context and goals"): it holds the world model (with its preprocessor), the
objective, and the :class:`~jepa_agent.agents.action_space.ActionSpaceSpec` — no
loop, no env, no evaluator. Env feedback reaches a planner only through the
:class:`~jepa_agent.agents.base.Context` the agent builds; actions are
evaluated in the env by the eval layer, once per episode.
"""

import contextlib
import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from jepa_agent.agents.action_space import ActionSpaceSpec
from jepa_agent.agents.base import Context, Goal, ObsGoal
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.envs.core import ObsDict
from jepa_agent.logging import NullRun, RunLogger
from jepa_agent.planning.objectives import ObjectiveFn

log = logging.getLogger(__name__)


class BasePlanner(ABC):
    """Freezes the world model and holds what every flat planner needs."""

    horizon_fs_actions: int
    """How far one plan imagines, in frameskip actions; concrete planners set it."""

    def __init__(
        self,
        wm: Any,  # structurally a JEPAWorldModel (encode/rollout/encoder.split); dummies in tests
        objective_fn: ObjectiveFn,
        preprocessor: Preprocessor,
        action_spec: ActionSpaceSpec,
        wandb_run: RunLogger | None = None,
    ) -> None:
        self.wm = wm
        self.wm.eval()
        for param in self.wm.parameters():
            param.requires_grad = False
        self.objective_fn = objective_fn
        self.preprocessor = preprocessor
        self.action_spec = action_spec
        self.action_dim = action_spec.action_dim
        self.device = next(wm.parameters()).device
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        self.logging_prefix = "plan_0"
        #: appended to per-replan log names — the per-sample protocol sets "_s<i>"
        self.logging_suffix = ""
        self.precision = "fp32"

    def _init_acceleration(self, precision: str = "fp32") -> None:
        """Opt-in bf16 autocast: a planner calls this explicitly from its own
        constructor (never via forwarded ``**kwargs``), so a planner that never
        calls it can't be switched to bf16 by an unrelated keyword argument."""
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be fp32|bf16, got {precision!r}")
        self.precision = precision
        if precision == "bf16" and torch.device(self.device).type != "cuda":
            log.warning(
                "%s: precision=bf16 has no effect off-CUDA (device=%s); running fp32.",
                type(self).__name__,
                self.device,
            )

    def _amp(self) -> contextlib.AbstractContextManager:
        """Autocast context for the rollout when precision='bf16' (CUDA only).
        A no-op context otherwise, so callers can wrap the rollout unconditionally."""
        if (
            self.precision == "bf16"
            and torch.cuda.is_available()
            and torch.device(self.device).type == "cuda"
        ):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @staticmethod
    def _fp32(z_dct: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor | None]:
        """Cast latents to fp32 so the objective's own arithmetic runs in fp32.

        This does NOT undo bf16 rounding: the latents arrive already rounded and
        the cast cannot recover what they lost, so it cannot stop a near-tie from
        swapping or a gradient from shifting. What it buys is that the reduction
        over the horizon, and the ranking built on it, are not themselves
        computed in bf16.
        """
        return {k: (v.float() if v is not None else None) for k, v in z_dct.items()}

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
