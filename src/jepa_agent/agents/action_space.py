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

    action_low: np.ndarray | None = None
    action_high: np.ndarray | None = None

    def __post_init__(self):
        if self.action_low is None and self.action_high is None:
            return
        if self.action_low is None or self.action_high is None:
            raise ValueError("both action bounds are required")
        low, high = np.asarray(self.action_low), np.asarray(self.action_high)
        if (
            low.shape != (self.env_action_dim,)
            or high.shape != low.shape
            or not np.isfinite([low, high]).all()
            or np.any(low >= high)
        ):
            raise ValueError("action bounds must be finite ordered raw-action vectors")
        if not np.isfinite(self.action_std).all() or np.any(self.action_std <= 0):
            raise ValueError("bounded actions require positive finite normalization std")

    def project(self, actions: torch.Tensor) -> torch.Tensor:
        """Project normalized blocks, preserving legacy behavior without bounds."""
        if self.action_low is None and self.action_high is None:
            return actions
        if self.action_low is None or self.action_high is None:
            raise ValueError("both action bounds are required")
        low = np.tile((self.action_low - self.action_mean) / self.action_std, self.frameskip)
        high = np.tile((self.action_high - self.action_mean) / self.action_std, self.frameskip)
        return actions.clamp(
            torch.as_tensor(low, device=actions.device, dtype=actions.dtype),
            torch.as_tensor(high, device=actions.device, dtype=actions.dtype),
        )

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
