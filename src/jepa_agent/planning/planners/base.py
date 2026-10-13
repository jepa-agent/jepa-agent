"""Planner base class: the shared surface of the flat optimizers.

A flat planner is a pure optimizer over one plan (docs/design/agents.md,
"Context and goals"): it holds the world model (with its preprocessor), the
objective, and the :class:`~jepa_agent.agents.action_space.ActionSpaceSpec` — no
loop, no env, no evaluator. Env feedback reaches a planner only through the
:class:`~jepa_agent.agents.base.Context` the agent builds; actions are
evaluated in the env by the eval layer, once per episode.
"""

import contextlib
import copy
import logging
from abc import ABC, abstractmethod
from typing import Any, cast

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
        # structurally a JEPAWorldModel: encode / rollout / rollout_from_z /
        # encoder.split. Tests pass dummies satisfying the same surface.
        wm: Any,
        objective_fn: ObjectiveFn,
        preprocessor: Preprocessor,
        action_spec: ActionSpaceSpec,
        wandb_run: RunLogger | None = None,
        raw_action_low=None,
        raw_action_high=None,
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
        self.action_bounds: tuple[torch.Tensor, torch.Tensor] | None = None
        if (raw_action_low is None) != (raw_action_high is None):
            raise ValueError("raw_action_low and raw_action_high must both be set or both be null")
        if raw_action_low is not None:
            values = []
            for name, value in (
                ("raw_action_low", raw_action_low),
                ("raw_action_high", raw_action_high),
                ("action_mean", action_spec.action_mean),
                ("action_std", action_spec.action_std),
            ):
                try:
                    tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"{name} must be a finite numeric vector") from exc
                if tensor.shape != (action_spec.env_action_dim,):
                    raise ValueError(f"{name} must have length {action_spec.env_action_dim} (1-D)")
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"{name} must be finite")
                values.append(tensor)
            low, high, mean, std = values
            if not (low < high).all():
                raise ValueError("raw_action_low must be strictly less than raw_action_high")
            if not (std > 0).all():
                raise ValueError("action_std must be positive")
            model_low = ((low - mean) / std).repeat(action_spec.frameskip)
            model_high = ((high - mean) / std).repeat(action_spec.frameskip)
            if not (torch.isfinite(model_low) & torch.isfinite(model_high)).all():
                raise ValueError("normalized action bounds must be finite")
            if not (model_low < model_high).all():
                raise ValueError("normalized action bounds must be strictly ordered")
            self.action_bounds = model_low, model_high
            log.info(
                "%s action bounds: raw=%s..%s; model=%s..%s",
                type(self).__name__,
                low.tolist(),
                high.tolist(),
                model_low.tolist(),
                model_high.tolist(),
            )
        else:
            log.info("%s action bounds: unbounded (reference parity)", type(self).__name__)
        self.wandb_run: RunLogger = wandb_run if wandb_run is not None else NullRun()
        self.logging_prefix = "plan_0"
        #: appended to per-replan log names — the per-sample protocol sets "_s<i>"
        self.logging_suffix = ""
        self.precision = "fp32"
        self.compile = False
        #: this planner's own predictor, passed to every rollout it makes. None
        #: means "whatever the world model holds", which is the uncompiled case.
        self.predictor: torch.nn.Module | None = None

    def _clamp_actions(self, actions: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Project proposals; identity when disabled. MPPI uses fs actions / scale."""
        if self.action_bounds is None:
            return actions
        low, high = self.action_bounds
        return actions.clamp(min=low.to(actions) / scale, max=high.to(actions) / scale)

    def _init_acceleration(self, precision: str = "fp32") -> None:
        """Opt-in reduced precision: a planner calls this explicitly from its own
        constructor (never via forwarded ``**kwargs``), so a planner that never
        calls it can't be switched by an unrelated keyword argument.

        ``bf16``       autocast the rollout; parameters stay fp32.
        ``bf16-full``  cast the parameters themselves, and the inputs with them.

        The two are different trades. Autocast leaves normalisation and the rest
        holding fp32 activations, which is why it can RAISE peak memory; casting
        the model makes those activations bf16 too. It also loses more precision,
        so it is a separate opt-in rather than a better default.
        """
        if precision not in ("fp32", "bf16", "bf16-full"):
            raise ValueError(f"precision must be fp32|bf16|bf16-full, got {precision!r}")
        self.precision = precision
        on_cuda = torch.device(self.device).type == "cuda"
        if precision != "fp32" and not on_cuda:
            log.warning(
                "%s: precision=%s has no effect off-CUDA (device=%s); running fp32.",
                type(self).__name__,
                precision,
                self.device,
            )
        #: the single source of truth for the full cast. Inputs are cast only when
        #: the MODEL was actually cast -- gating them on the string alone would cast
        #: inputs off-CUDA while the model stayed fp32, which is exactly the
        #: "Input type (float) and bias type (BFloat16)" crash.
        self._full_bf16 = precision == "bf16-full" and on_cuda
        if self._full_bf16:
            # Plan with a private bf16 copy. Module.to() works in place, and the
            # world model is shared with reporting and test-time adaptation, which
            # feed it fp32; casting the shared object breaks both. The fp32 original
            # stays where its owner put it, costing about one model's worth of memory.
            self._source_wm = self.wm
            self.wm = copy.deepcopy(self._source_wm).to(torch.bfloat16)

    def _refresh_full_cast(self) -> None:
        """Under ``bf16-full``, copy the shared model's current weights into the
        private bf16 copy. Called first in every ``plan()``, so changes made to the
        shared model between plans -- test-time adaptation, and its ``restore()`` --
        reach the planner. Copies into the existing tensors, so a compiled
        predictor keeps tracing the same ones."""
        if getattr(self, "_full_bf16", False):
            with torch.no_grad():
                self.wm.load_state_dict(self._source_wm.state_dict(), strict=True)

    def _cast_in(self, x):
        """Cast rollout/encode inputs to bf16 under the full cast, else identity.

        Floating tensors ONLY. A dict here can also carry integer indices or
        boolean masks, and casting those corrupts them.
        """
        if not getattr(self, "_full_bf16", False):
            return x
        if isinstance(x, dict):
            return {k: self._cast_in(v) for k, v in x.items()}
        if torch.is_tensor(x) and x.is_floating_point():
            return x.to(torch.bfloat16)
        return x

    def _amp(self) -> contextlib.AbstractContextManager:
        """Autocast context for the rollout when precision='bf16' (CUDA only).
        A no-op context otherwise, so callers can wrap the rollout unconditionally.

        Returns a no-op for ``bf16-full`` as well: the weights are already bf16,
        so autocast on top would be redundant.
        """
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

    def _init_compile(self, compile: bool = False) -> None:
        """Opt-in ``torch.compile`` of the world model's predictor, for THIS planner.

        A planner calls this explicitly from its own constructor, never via
        forwarded ``**kwargs``, so a planner that does not call it cannot be
        switched to compile by an unrelated keyword argument.

        The compiled module is kept on the planner and handed to each rollout,
        rather than assigned onto ``wm.predictor``. Assigning would change a
        world model the caller may hand to another planner, and that planner
        would then run compiled while its own setting said otherwise -- which
        is exactly the comparison this option exists to measure. Nothing here
        mutates the world model, so a planner always runs what it configured
        and ``state_dict()`` never grows ``_orig_mod.`` prefixes.
        """
        self.compile = compile
        predictor = getattr(self.wm, "predictor", None)
        if not compile or predictor is None:
            return
        # No suppress_errors: a genuine compilation failure should raise rather
        # than fall back to eager while compile=True was explicitly requested,
        # which would look like a speedup had been applied when none was. Graph
        # breaks are normal and are not raised.
        # torch.compile is typed as returning a bare callable; at runtime it
        # returns an OptimizedModule, which is the nn.Module the rollout expects.
        self.predictor = cast(torch.nn.Module, torch.compile(predictor, dynamic=True))
        log.info("%s: torch.compile'd predictor (dynamic=True)", type(self).__name__)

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
