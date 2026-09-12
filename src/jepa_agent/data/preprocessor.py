"""(De)normalization of actions/states/proprio and the visual transform.

A ``Preprocessor`` is built from dataset statistics and shared by the trainer,
planners, and the evaluator so that all consumers see identically scaled data.
"""

from collections.abc import Callable

import numpy as np
import torch
from einops import rearrange

from jepa_agent.modalities import Modality, ObsDict


class Preprocessor:
    def __init__(
        self,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        proprio_mean: torch.Tensor,
        proprio_std: torch.Tensor,
        transform: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self.action_mean = action_mean
        self.action_std = action_std
        self.state_mean = state_mean
        self.state_std = state_std
        self.proprio_mean = proprio_mean
        self.proprio_std = proprio_std
        self.transform = transform

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """actions: (b, t, action_dim)."""
        return (actions - self.action_mean) / self.action_std

    def denormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """actions: (b, t, action_dim)."""
        return actions * self.action_std + self.action_mean

    def normalize_proprios(self, proprio: torch.Tensor) -> torch.Tensor:
        """proprio: (..., proprio_dim)."""
        return (proprio - self.proprio_mean) / self.proprio_std

    def normalize_states(self, state: torch.Tensor) -> torch.Tensor:
        """state: (..., state_dim)."""
        return (state - self.state_mean) / self.state_std

    def preprocess_obs_visual(self, obs_visual: torch.Tensor) -> torch.Tensor:
        return rearrange(obs_visual, "b t h w c -> b t c h w") / 255.0

    def transform_obs_visual(self, obs_visual: np.ndarray | torch.Tensor) -> torch.Tensor:
        transformed = torch.as_tensor(np.asarray(obs_visual))
        transformed = self.preprocess_obs_visual(transformed)
        # Flatten (b, t) for the transform: torchvision Resize can't interpolate
        # 5-D input (a no-op when frames already match the target size).
        b = transformed.shape[0]
        transformed = rearrange(transformed, "b t c h w -> (b t) c h w")
        transformed = self.transform(transformed)
        return rearrange(transformed, "(b t) c h w -> b t c h w", b=b)

    def transform_obs(self, obs: ObsDict) -> dict[Modality, torch.Tensor]:
        """numpy obs dict (visual uint8 b t h w c, proprio) -> normalized tensors."""
        return {
            Modality.VISUAL: self.transform_obs_visual(obs[Modality.VISUAL]),
            Modality.PROPRIO: self.normalize_proprios(
                torch.as_tensor(np.asarray(obs[Modality.PROPRIO]))
            ),
        }
