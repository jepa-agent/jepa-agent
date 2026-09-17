"""Planner base class: the shared surface of the flat optimizers.

A flat planner is a pure optimizer over one plan (docs/design/agents.md,
"Context and goals"): it holds the world model (with its preprocessor), the
objective, and the :class:`~jepa_agent.agents.action_space.ActionSpaceSpec` — no
loop, no env, no evaluator. Env feedback reaches a planner only through the
:class:`~jepa_agent.agents.base.Context` the agent builds; actions are
evaluated in the env by the eval layer, once per episode.
"""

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
        self.compile = False
        self._compile_checked = False  # one-time post-rollout compile-status log
        self._compile_baseline = (0, 0)  # (ok frames, graph breaks) at compile time

    def _init_compile(self, compile: bool = False) -> None:
        """Opt-in ``torch.compile`` of the world model's predictor.

        A planner calls this explicitly from its own constructor, never via
        forwarded ``**kwargs``, so a planner that does not call it cannot be
        switched to compile by an unrelated keyword argument.

        CAUTION: this replaces ``self.wm.predictor`` with a compiled module IN
        PLACE on a possibly shared world model. If the same ``wm`` is handed to
        another planner, that planner silently receives an already-compiled
        predictor; that case is detected below and reused rather than
        double-wrapped, but the other planner's own status log never runs. Do
        not compile a model you intend to checkpoint afterwards — a later
        ``state_dict()`` would carry ``_orig_mod.`` key prefixes.
        """
        self.compile = compile
        if not compile or getattr(self.wm, "predictor", None) is None:
            return
        from torch._dynamo import OptimizedModule
        from torch._dynamo.utils import counters

        if isinstance(self.wm.predictor, OptimizedModule):
            log.warning(
                "%s: wm.predictor is already torch.compile'd (shared with another "
                "planner) — reusing it, not double-wrapping.",
                type(self).__name__,
            )
        else:
            # No suppress_errors: a genuine compilation failure should raise rather
            # than fall back to eager while compile=True was explicitly requested,
            # which would look like a speedup had been applied when none was. Graph
            # breaks are normal and are reported below, not raised.
            self.wm.predictor = torch.compile(self.wm.predictor, dynamic=True)
            log.info("%s: torch.compile'd predictor (dynamic=True)", type(self).__name__)
        # Snapshot BEFORE this planner's first rollout: the counters are
        # process-wide and cumulative, so without a baseline, earlier compilation
        # in this process would be attributed to this planner.
        frames: dict = counters.get("frames", {})
        self._compile_baseline = (
            frames.get("ok", 0),
            sum(counters.get("graph_break", {}).values()),
        )

    def _log_compile_status(self) -> None:
        """Once, after the first real rollout: an APPROXIMATE signal for whether
        compile newly traced a frame since this planner's own call.

        KNOWN LIMITATION: these counters track new COMPILATIONS, not EXECUTIONS.
        A predictor reused from another planner is genuinely running compiled
        code yet shows a zero delta here, and unrelated compilation elsewhere in
        the process inflates it. Treat it as a hint; wall-clock and memory
        profiling are the source of truth for whether compile helped.
        """
        if not self.compile or self._compile_checked:
            return
        self._compile_checked = True
        from torch._dynamo.utils import counters

        frames: dict = counters.get("frames", {})
        ok = frames.get("ok", 0) - self._compile_baseline[0]
        breaks = sum(counters.get("graph_break", {}).values()) - self._compile_baseline[1]
        if ok <= 0:
            log.info(
                "%s: no NEW torch.compile frame traced since this planner's compile "
                "call (delta=%d) — expected if the predictor was already compiled or "
                "cached. Check profiling, not this counter, for a speedup.",
                type(self).__name__,
                ok,
            )
        else:
            log.info(
                "%s: torch.compile traced %d new frame(s), %d graph break(s)",
                type(self).__name__,
                ok,
                breaks,
            )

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
