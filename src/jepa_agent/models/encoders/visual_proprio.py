"""The default observation encoder: a visual backbone with proprio fused in."""

from collections.abc import Mapping

import torch
from einops import repeat

from jepa_agent.models.base import FROZEN_FEATURES, Encoder, Fusion, Modality


class VisualProprioEncoder(Encoder):
    """Encodes ``{"visual", "proprio"}`` observations into one token latent.

    The visual backbone produces ``(b, t, p, d_v)`` tokens; the optional proprio
    encoder produces one ``(b, t, 1, d_p)`` token per frame, fused per
    :class:`~jepa_agent.models.base.Fusion`:

    - ``BROADCAST``: proprio is repeated ``num_proprio_repeat`` times, copied
      onto every visual token, and concatenated on the embedding axis, so
      ``z`` is ``(b, t, p, d_v + d_p * num_proprio_repeat)``.
    - ``TOKEN``: proprio becomes one extra token, so ``z`` is ``(b, t, p + 1, d)``
      and the proprio encoder must match the visual width.

    :meth:`split` undoes the fusion; the ``PROPRIO`` key is absent when there
    is no proprio encoder.

    An observation may carry frozen features, the output of the visual encoder's frozen
    part, under ``frozen_features`` (:mod:`jepa_agent.data.feature_cache`); the visual
    encoder's ``encode_frozen`` then runs only its trainable part on them, and frames, when
    the observation also has them, are left to whatever else reads them.
    """

    def __init__(
        self,
        *,
        visual: Encoder,
        proprio: Encoder | None = None,
        fusion: Fusion | str = Fusion.BROADCAST,
        num_proprio_repeat: int = 1,
    ) -> None:
        super().__init__()
        self.visual = visual
        self.proprio = proprio
        self.fusion = Fusion(fusion)
        self.num_proprio_repeat = num_proprio_repeat
        self.modalities = (
            (Modality.VISUAL,) if proprio is None else (Modality.VISUAL, Modality.PROPRIO)
        )

        # width proprio occupies in z under BROADCAST (0 = no proprio)
        self.proprio_dim = 0 if proprio is None else proprio.emb_dim * num_proprio_repeat

        match self.fusion:
            case Fusion.BROADCAST:
                self.emb_dim = visual.emb_dim + self.proprio_dim
                self.num_tokens = visual.num_tokens
            case Fusion.TOKEN:
                if proprio is not None and proprio.emb_dim != visual.emb_dim:
                    raise ValueError(
                        f"TOKEN fusion needs proprio.emb_dim == visual.emb_dim, got "
                        f"{proprio.emb_dim} != {visual.emb_dim}"
                    )
                self.emb_dim = visual.emb_dim
                self.num_tokens = visual.num_tokens + (0 if proprio is None else 1)
            case _:
                raise ValueError(f"Unknown {fusion=}")

    @property
    def has_proprio(self) -> bool:
        return self.proprio is not None

    def forward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if FROZEN_FEATURES in obs:  # the frozen part's output, cached
            encode_frozen = getattr(self.visual, "encode_frozen", None)
            if encode_frozen is None:
                raise ValueError(
                    f"{type(self.visual).__name__} cannot read frozen features: it has no "
                    "frozen part"
                )
            z = encode_frozen(obs[FROZEN_FEATURES])
        else:
            z = self.visual(obs[Modality.VISUAL])  # (b, t, p, d_v)
        if self.proprio is None:
            return z
        z_p = self.proprio(obs[Modality.PROPRIO])  # (b, t, 1, d_p)
        if self.fusion is Fusion.TOKEN:
            return torch.cat([z, z_p], dim=2)
        z_p = repeat(z_p, "b t 1 d -> b t p d", p=z.shape[2])
        z_p = z_p.repeat(1, 1, 1, self.num_proprio_repeat)
        return torch.cat([z, z_p], dim=3)

    def split(self, z: torch.Tensor) -> dict[Modality, torch.Tensor]:
        if self.proprio is None:
            return {Modality.VISUAL: z}
        if self.fusion is Fusion.TOKEN:
            return {Modality.VISUAL: z[:, :, :-1], Modality.PROPRIO: z[:, :, -1:]}
        # every token carries the same copy: read token 0's first repeat
        start = z.shape[-1] - self.proprio_dim
        return {
            Modality.VISUAL: z[..., :start],
            Modality.PROPRIO: z[:, :, :1, start : start + self.proprio.emb_dim],
        }
