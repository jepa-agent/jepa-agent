"""ActionSpaceSpec: the single owner of the model <-> env action conversions.

Two currencies, one converter. The model side (agents, planners, the episode)
speaks normalized **frameskip actions**, ``(B, T_fs, action_dim)`` with
``action_dim = env_action_dim * frameskip``; the env side (executors, envs)
speaks raw **env actions**, ``(B, T_fs * frameskip, env_action_dim)``, numpy
at the boundary. Normalization is per env-action dim and applied at the env
stride, then flattened — matching how datasets store actions — so
``to_fs(to_env(x)) == x`` up to float rounding and replay through ``to_env``
is deterministic. Count conversions divide exactly or raise, never silently
floor.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from einops import rearrange


@dataclass(frozen=True)
class ActionSpaceSpec:
    """World-shape facts of one action space, and the conversions they imply."""

    frameskip: int
    """Env steps per frameskip action (the integer ratio)."""

    env_action_dim: int
    """Dimension of one raw env action."""

    action_mean: np.ndarray
    """(env_action_dim,) normalization mean, env stride."""

    action_std: np.ndarray
    """(env_action_dim,) normalization std, env stride."""

    @property
    def action_dim(self) -> int:
        """Frameskip-action dim (= ``env_action_dim * frameskip``)."""
        return self.env_action_dim * self.frameskip

    @property
    def fs_noop(self) -> torch.Tensor:
        """(action_dim,) the env NO-OP in model currency: ``normalize(0_env)``
        tiled across the frameskip — ``-mean/std``, not the zero tensor."""
        noop = -torch.as_tensor(self.action_mean) / torch.as_tensor(self.action_std)
        return noop.repeat(self.frameskip).float()

    def model_bounds(self, raw_low: Any, raw_high: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw env action bounds -> (action_dim,) model-currency bounds, tiled
        across the frameskip the way ``to_env`` reads them back."""
        values = []
        for name, value in (
            ("raw_action_low", raw_low),
            ("raw_action_high", raw_high),
            ("action_mean", self.action_mean),
            ("action_std", self.action_std),
        ):
            try:
                tensor = torch.as_tensor(value, dtype=torch.float32)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"{name} must be a finite numeric vector") from exc
            if tensor.shape != (self.env_action_dim,):
                raise ValueError(f"{name} must have length {self.env_action_dim} (1-D)")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} must be finite")
            values.append(tensor)
        low, high, mean, std = values
        if not (low < high).all():
            raise ValueError("raw_action_low must be strictly less than raw_action_high")
        if not (std > 0).all():
            raise ValueError("action_std must be positive")
        model_low = ((low - mean) / std).repeat(self.frameskip)
        model_high = ((high - mean) / std).repeat(self.frameskip)
        if not (torch.isfinite(model_low) & torch.isfinite(model_high)).all():
            raise ValueError("normalized action bounds must be finite")
        if not (model_low < model_high).all():
            raise ValueError("normalized action bounds must be strictly ordered")
        return model_low, model_high

    def to_env(self, actions: torch.Tensor) -> np.ndarray:
        """(B, T_fs, action_dim) normalized fs actions -> (B, T_fs * frameskip,
        env_action_dim) raw env actions. Device-agnostic: the stats follow
        ``actions`` (a GPU planner's output lands here directly)."""
        env = rearrange(actions, "b t (f d) -> b (t f) d", f=self.frameskip)
        std = torch.as_tensor(self.action_std, dtype=env.dtype, device=env.device)
        mean = torch.as_tensor(self.action_mean, dtype=env.dtype, device=env.device)
        return (env * std + mean).cpu().numpy()

    def to_fs(self, env_actions: np.ndarray) -> torch.Tensor:
        """Inverse of :meth:`to_env`."""
        raw = torch.as_tensor(np.asarray(env_actions), dtype=torch.float32)
        normed = (raw - torch.as_tensor(self.action_mean)) / torch.as_tensor(self.action_std)
        return rearrange(normed, "b (t f) d -> b t (f d)", f=self.frameskip)

    def to_fs_count(self, n_env_steps: int, name: str = "n_env_steps") -> int:
        """Env-step count -> fs-action count, exactly — a remainder means the
        wrong unit (or an incompatible frameskip) and raises."""
        if n_env_steps % self.frameskip:
            raise ValueError(
                f"{name}={n_env_steps} env steps is not divisible by frameskip={self.frameskip}"
            )
        return n_env_steps // self.frameskip
