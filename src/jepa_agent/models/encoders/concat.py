"""Named parts of an input, each through an encoder, the outputs concatenated."""

from collections.abc import Mapping
from typing import Any

import torch

from jepa_agent.models.base import Encoder, Fusion, Modality


class ConcatEncoder(Encoder):
    """Encodes the named parts of an input, each with an encoder, and concatenates their
    tokens per :class:`~jepa_agent.models.base.Fusion`, in part order.

    The input is a dict keyed by part name, such as an observation's ``visual`` and
    ``proprio``; or, with ``channels``, one tensor whose channel axis stacks the parts,
    such as the ``side`` and ``wrist`` views of one scene. Each part has its own encoder
    (``encoders``, keyed by part name), or every part runs one shared ``encoder``, which is
    registered once and needs ``channels`` to name the parts.

    - ``TOKEN`` concatenates on the token axis: ``num_tokens`` is the sum of the parts',
      which must agree on ``emb_dim``.
    - ``BROADCAST`` concatenates on the embedding axis: ``emb_dim`` is the sum of the
      parts' widths, each times its count in ``repeats`` (default 1). The parts must agree
      on ``num_tokens``, except that a one-token part is copied onto every token.

    A part's encoder is the attribute of its name (``encoder.visual``), so state-dict keys
    follow the part names. :meth:`parts` takes a latent apart into one latent per part,
    :meth:`split` into one per modality, and ``part_slices`` locates each part on the
    concatenated axis.
    """

    def __init__(
        self,
        encoders: Mapping[str, Encoder] | None = None,
        *,
        encoder: Encoder | None = None,
        channels: Mapping[str, int] | None = None,
        fusion: Fusion | str = Fusion.TOKEN,
        repeats: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        if (encoder is None) == (encoders is None):
            raise ValueError("pass one shared encoder or encoders, one per part")
        if encoder is not None and channels is None:
            raise ValueError("a shared encoder needs channels to name the parts")
        self.channels = None if channels is None else {str(k): int(c) for k, c in channels.items()}
        names = list(self.channels or {}) if encoders is None else [str(k) for k in encoders]
        if not names:
            raise ValueError("a ConcatEncoder needs at least one part")
        if self.channels is not None:
            if list(self.channels) != names:
                raise ValueError(f"channels name the parts {list(self.channels)}, not {names}")
            if min(self.channels.values()) < 1:
                raise ValueError(f"channels must be positive counts, got {self.channels}")
        unknown = set(repeats or {}) - set(names)
        if unknown:
            raise ValueError(f"repeats name no part: {sorted(unknown)}")
        self.part_names = tuple(names)
        self.shared = encoder is not None
        self.fusion = Fusion(fusion)
        self.repeats = {name: int((repeats or {}).get(name, 1)) for name in names}
        parts = [encoder] * len(names) if encoder is not None else list((encoders or {}).values())
        self.modalities = tuple(dict.fromkeys(m for part in parts for m in part.modalities))
        self._layout(parts)
        # registered last, so a part named after an attribute fails here
        if encoder is not None:
            self.encoder = encoder
        else:
            for name, part in zip(names, parts, strict=True):
                self.add_module(name, part)

    def _layout(self, parts: list[Any]) -> None:
        self.widths = {n: int(p.emb_dim) for n, p in zip(self.part_names, parts, strict=True)}
        self.counts = {n: int(p.num_tokens) for n, p in zip(self.part_names, parts, strict=True)}
        if min(self.repeats.values()) < 1:
            raise ValueError(f"repeats must be positive counts, got {self.repeats}")
        if self.fusion is Fusion.TOKEN:
            if len(set(self.widths.values())) != 1:
                raise ValueError(f"TOKEN fusion needs one emb_dim, got {self.widths}")
            if set(self.repeats.values()) != {1}:
                raise ValueError("TOKEN fusion does not repeat parts")
            self.emb_dim, self.num_tokens = parts[0].emb_dim, sum(self.counts.values())
            sizes = list(self.counts.values())
        else:
            # a part that fuses modalities on the token axis splits into fewer tokens per
            # modality, which no longer line up with the other parts' tokens
            for n, p in zip(self.part_names, parts, strict=True):
                if (
                    isinstance(p, ConcatEncoder)
                    and p.fusion is Fusion.TOKEN
                    and len(p.modalities) > 1
                ):
                    raise ValueError(
                        f"BROADCAST fusion cannot take part {n!r}, which fuses {p.modalities} "
                        "on the token axis"
                    )
            grids = set(self.counts.values()) - {1}
            if len(grids) > 1:
                raise ValueError(f"BROADCAST fusion needs one token count, got {self.counts}")
            sizes = [self.widths[n] * self.repeats[n] for n in self.part_names]
            self.emb_dim, self.num_tokens = sum(sizes), grids.pop() if grids else 1
        starts = [sum(sizes[:k]) for k in range(len(sizes))]
        self.part_slices = {
            n: slice(s, s + size) for n, s, size in zip(self.part_names, starts, sizes, strict=True)
        }

    def part_encoder(self, name: str) -> Encoder:
        part = self.encoder if self.shared else getattr(self, name)
        assert isinstance(part, Encoder)
        return part

    def forward(self, x: Any) -> torch.Tensor:
        """``{part: (b, t, ...)}``, or with ``channels`` one ``(b, t, sum(channels), H, W)``
        tensor -> ``(b, t, num_tokens, emb_dim)``."""
        if self.channels is None:
            inputs = [x[name] for name in self.part_names]
        else:
            if x.shape[2] != sum(self.channels.values()):
                raise ValueError(
                    f"expected {sum(self.channels.values())} channels, got {x.shape[2]}"
                )
            inputs = list(x.split(list(self.channels.values()), dim=2))
        latents = [self.part_encoder(n)(i) for n, i in zip(self.part_names, inputs, strict=True)]
        if len(latents) == 1 and self.repeats[self.part_names[0]] == 1:
            return latents[0]
        if self.fusion is Fusion.TOKEN:
            return torch.cat(latents, dim=2)
        return torch.cat(
            [
                z.expand(-1, -1, self.num_tokens, -1).repeat(1, 1, 1, self.repeats[n])
                for n, z in zip(self.part_names, latents, strict=True)
            ],
            dim=3,
        )

    def parts(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each part's latent out of a concatenated ``z``: under ``BROADCAST`` a repeated
        part's first copy, and a one-token part's first token."""
        if self.fusion is Fusion.TOKEN:
            return {n: z[:, :, s] for n, s in self.part_slices.items()}
        out = {}
        for n, s in self.part_slices.items():
            part = z[..., s.start : s.start + self.widths[n]]
            out[n] = part[:, :, :1] if self.counts[n] == 1 else part
        return out

    def split(self, z: torch.Tensor) -> dict[Modality, torch.Tensor]:
        """One latent per modality: each part split by its own encoder, and the parts of
        one modality concatenated as fused (all camera views are one visual latent)."""
        groups: dict[Modality, list[torch.Tensor]] = {}
        for name, latent in self.parts(z).items():
            for modality, view in self.part_encoder(name).split(latent).items():
                groups.setdefault(modality, []).append(view)
        return {
            m: views[0] if len(views) == 1 else self._join(views) for m, views in groups.items()
        }

    def _join(self, views: list[torch.Tensor]) -> torch.Tensor:
        if self.fusion is Fusion.TOKEN:
            return torch.cat(views, dim=2)
        return torch.cat([v.expand(-1, -1, self.num_tokens, -1) for v in views], dim=3)
