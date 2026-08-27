"""Action/proprio conditioning strategies.

An :class:`ActionConditioner` decides how action and proprio embeddings enter the
latent ``z`` and how to slice them back out. Adding a new conditioning scheme
(cross-attention, FiLM, ...) means implementing this interface and adding one
config under ``configs/model/conditioning/`` — ``JEPAWorldModel.forward`` does not
change.

Proprio is optional: construct with ``proprio_emb_dim=0`` (config
``model/proprio_encoder=none``) and every accessor degrades gracefully.
"""

from abc import ABC, abstractmethod

import torch
from einops import repeat

ObsEmb = dict[str, torch.Tensor | None]


class ActionConditioner(ABC):
    """Geometry of one latent layout.

    Attributes:
        proprio_dim: width proprio occupies in ``z`` (post-repeat; 0 = no proprio).
        action_dim: width actions occupy in ``z`` (post-repeat).
    """

    def __init__(
        self,
        proprio_emb_dim: int,
        action_emb_dim: int,
        num_proprio_repeat: int = 1,
        num_action_repeat: int = 1,
    ) -> None:
        self.proprio_emb_dim = proprio_emb_dim
        self.action_emb_dim = action_emb_dim
        self.num_proprio_repeat = num_proprio_repeat
        self.num_action_repeat = num_action_repeat
        self.proprio_dim = proprio_emb_dim * num_proprio_repeat
        self.action_dim = action_emb_dim * num_action_repeat

    @property
    def has_proprio(self) -> bool:
        return self.proprio_dim > 0

    @abstractmethod
    def concat(
        self, visual: torch.Tensor, proprio: torch.Tensor | None, act: torch.Tensor
    ) -> torch.Tensor:
        """(b,t,p,d) visual + (b,t,d_p) proprio + (b,t,d_a) action embeddings -> z."""

    @abstractmethod
    def separate(self, z: torch.Tensor) -> tuple[ObsEmb, torch.Tensor]:
        """z -> ({"visual", "proprio"}, action embedding), de-tiled/de-repeated."""

    @abstractmethod
    def visual(self, z: torch.Tensor) -> torch.Tensor:
        """The visual-only part of z (still tiled/tokenized as laid out)."""

    @abstractmethod
    def proprio(self, z: torch.Tensor) -> torch.Tensor | None:
        """The proprio part of z as laid out (tiled for feature concat); None if absent."""

    @abstractmethod
    def visual_proprio(self, z: torch.Tensor) -> torch.Tensor:
        """Everything except the action part of z."""

    @abstractmethod
    def replace_actions(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Overwrite the action part of z with fresh embeddings, in place."""

    @abstractmethod
    def num_tokens(self, num_patches: int) -> int:
        """Token count per frame after conditioning (predictor's patch axis)."""

    @abstractmethod
    def predictor_dim(self, encoder_emb_dim: int) -> int:
        """Feature width per token after conditioning (predictor's model dim)."""


class TokenConcat(ActionConditioner):
    """Proprio and action appended as extra tokens (legacy ``concat_dim=0``)."""

    def concat(
        self, visual: torch.Tensor, proprio: torch.Tensor | None, act: torch.Tensor
    ) -> torch.Tensor:
        parts = [visual]
        if proprio is not None and self.has_proprio:
            parts.append(proprio.unsqueeze(2))
        parts.append(act.unsqueeze(2))
        return torch.cat(parts, dim=2)  # (b, t, p + 1 or 2, d)

    def separate(self, z: torch.Tensor) -> tuple[ObsEmb, torch.Tensor]:
        if self.has_proprio:
            return {"visual": z[:, :, :-2, :], "proprio": z[:, :, -2, :]}, z[:, :, -1, :]
        return {"visual": z[:, :, :-1, :], "proprio": None}, z[:, :, -1, :]

    def visual(self, z: torch.Tensor) -> torch.Tensor:
        return z[:, :, : -self._extra_tokens, :]

    def proprio(self, z: torch.Tensor) -> torch.Tensor | None:
        return z[:, :, -2, :] if self.has_proprio else None

    def visual_proprio(self, z: torch.Tensor) -> torch.Tensor:
        return z[:, :, :-1, :]

    def replace_actions(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        z[:, :, -1, :] = act_emb
        return z

    def num_tokens(self, num_patches: int) -> int:
        return num_patches + self._extra_tokens

    def predictor_dim(self, encoder_emb_dim: int) -> int:
        return encoder_emb_dim

    @property
    def _extra_tokens(self) -> int:
        return 2 if self.has_proprio else 1


class FeatureConcat(ActionConditioner):
    """Proprio/action tiled across patches and concatenated on the feature dim,
    each repeated ``num_*_repeat`` times (legacy ``concat_dim=1``)."""

    def concat(
        self, visual: torch.Tensor, proprio: torch.Tensor | None, act: torch.Tensor
    ) -> torch.Tensor:
        parts = [visual]
        if proprio is not None and self.has_proprio:
            proprio_tiled = repeat(proprio.unsqueeze(2), "b t 1 a -> b t f a", f=visual.shape[2])
            parts.append(proprio_tiled.repeat(1, 1, 1, self.num_proprio_repeat))
        act_tiled = repeat(act.unsqueeze(2), "b t 1 a -> b t f a", f=visual.shape[2])
        parts.append(act_tiled.repeat(1, 1, 1, self.num_action_repeat))
        return torch.cat(parts, dim=3)  # (b, t, p, d + proprio_dim + action_dim)

    def separate(self, z: torch.Tensor) -> tuple[ObsEmb, torch.Tensor]:
        z_visual = self.visual(z)
        z_act = z[..., -self.action_dim :]
        # de-tile: every patch carries the same copy, so take patch 0's first repeat
        z_act = z_act[:, :, 0, : self.action_dim // self.num_action_repeat]
        z_proprio: torch.Tensor | None = None
        if self.has_proprio:
            z_proprio = self.proprio(z)
            assert z_proprio is not None
            z_proprio = z_proprio[:, :, 0, : self.proprio_dim // self.num_proprio_repeat]
        return {"visual": z_visual, "proprio": z_proprio}, z_act

    def visual(self, z: torch.Tensor) -> torch.Tensor:
        drop = self.proprio_dim + self.action_dim
        return z[..., :-drop] if drop > 0 else z

    def proprio(self, z: torch.Tensor) -> torch.Tensor | None:
        if not self.has_proprio:
            return None
        return z[..., -(self.proprio_dim + self.action_dim) : -self.action_dim]

    def visual_proprio(self, z: torch.Tensor) -> torch.Tensor:
        return z[..., : -self.action_dim] if self.action_dim > 0 else z

    def replace_actions(self, z: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=z.shape[2])
        z[..., -self.action_dim :] = act_tiled.repeat(1, 1, 1, self.num_action_repeat)
        return z

    def num_tokens(self, num_patches: int) -> int:
        return num_patches

    def predictor_dim(self, encoder_emb_dim: int) -> int:
        return encoder_emb_dim + self.proprio_dim + self.action_dim
