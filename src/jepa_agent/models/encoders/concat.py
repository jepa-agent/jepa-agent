"""Named parts of an input, each through an encoder, the outputs concatenated."""

import math
from collections.abc import Mapping
from typing import Any

import torch

from jepa_agent.models.base import FROZEN_FEATURES, Encoder, Fusion, Modality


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
      parts' widths. The parts must agree on ``num_tokens``, except that a one-token part
      is copied onto every token.

    A part's encoder is the attribute of its name (``encoder.visual``), so state-dict keys
    follow the part names. :meth:`parts` takes a latent apart into one latent per part,
    :meth:`split` into one per modality, and ``part_slices`` locates each part on the
    concatenated axis. ``grids`` records the latent's square token grids
    (:func:`token_grids`), which :class:`~jepa_agent.models.encoders.GridPool` and the
    pixel decoders read.

    A dict input may carry frozen features under ``frozen_features`` (the output of the
    ``visual`` part's frozen part, cached by :mod:`jepa_agent.data.feature_cache`); the
    ``visual`` part's ``encode_frozen`` then runs only its trainable part on them, and the
    frames, when the input also has them, are left to whatever else reads them.
    """

    def __init__(
        self,
        encoders: Mapping[str, Encoder] | None = None,
        *,
        encoder: Encoder | None = None,
        channels: Mapping[str, int] | None = None,
        fusion: Fusion | str = Fusion.TOKEN,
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
        self.part_names = tuple(names)
        self.shared = encoder is not None
        self.fusion = Fusion(fusion)
        parts = [encoder] * len(names) if encoder is not None else list((encoders or {}).values())
        if self.channels is not None:
            for name, part in zip(names, parts, strict=True):
                if isinstance(part, ConcatEncoder) and part.channels is None:
                    raise ValueError(
                        f"part {name!r} is a channel slice, but its ConcatEncoder takes a dict "
                        f"keyed by {list(part.part_names)}; give it channels"
                    )
                inner = input_channels(part)
                if inner is not None and inner != self.channels[name]:
                    raise ValueError(
                        f"part {name!r} is {self.channels[name]} channels, but its encoder "
                        f"splits {inner}"
                    )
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
        if self.fusion is Fusion.TOKEN:
            if len(set(self.widths.values())) != 1:
                raise ValueError(f"TOKEN fusion needs one emb_dim, got {self.widths}")
            self.emb_dim, self.num_tokens = parts[0].emb_dim, sum(self.counts.values())
            sizes = list(self.counts.values())
        else:
            grids = set(self.counts.values()) - {1}
            if len(grids) > 1:
                raise ValueError(f"BROADCAST fusion needs one token count, got {self.counts}")
            sizes = [self.widths[n] for n in self.part_names]
            self.emb_dim, self.num_tokens = sum(sizes), grids.pop() if grids else 1
        starts = [sum(sizes[:k]) for k in range(len(sizes))]
        self.part_slices = {
            n: slice(s, s + size) for n, s, size in zip(self.part_names, starts, sizes, strict=True)
        }
        self.grids = self._grids(parts)
        self.split_layout = self._split_layout(parts)

    def _grids(self, parts: list[Any]) -> tuple[int, ...]:
        """The token count of each square grid in the latent, in token order: ``TOKEN``
        puts the parts' grids one after another, ``BROADCAST`` keeps the grids the parts
        share (a one-token part is copied onto them); empty when the parts give no such
        layout. One part passes its own through under either fusion."""
        layouts = [token_grids(p) for p in parts]
        if self.fusion is Fusion.TOKEN:
            return sum(layouts, ()) if all(layouts) else ()
        shared = {g for g, p in zip(layouts, parts, strict=True) if p.num_tokens != 1} or {(1,)}
        return shared.pop() if len(shared) == 1 else ()

    def _split_layout(self, parts: list[Any]) -> dict[Modality, tuple[int, int]]:
        """``(tokens, width)`` of each modality's latent in :meth:`split`, refusing parts
        whose latents of one modality cannot be joined: ``TOKEN`` stacks them on the
        token axis, so they need one width; ``BROADCAST`` puts them side by side on every
        token, so each has this encoder's tokens or one token to copy."""
        views: dict[Modality, list[tuple[int, int]]] = {}
        for part in parts:
            for modality, layout in _split_layout(part).items():
                views.setdefault(modality, []).append(layout)
        joined = {}
        for modality, layouts in views.items():
            counts, widths = [k for k, _ in layouts], [w for _, w in layouts]
            if len(layouts) == 1:
                joined[modality] = layouts[0]
            elif self.fusion is Fusion.TOKEN:
                if len(set(widths)) > 1:
                    raise ValueError(
                        f"TOKEN fusion stacks the {modality} latents of its parts, but their "
                        f"widths differ: {widths}"
                    )
                joined[modality] = (sum(counts), widths[0])
            else:
                if set(counts) - {1, self.num_tokens}:
                    raise ValueError(
                        f"BROADCAST fusion joins the {modality} latents of its parts on every "
                        f"token, but they have {counts} tokens, not {self.num_tokens} or 1"
                    )
                joined[modality] = (max(counts), sum(widths))
        return joined

    def part_encoder(self, name: str) -> Encoder:
        part = self.encoder if self.shared else getattr(self, name)
        assert isinstance(part, Encoder)
        return part

    def forward(self, x: Any) -> torch.Tensor:
        """``{part: (b, t, ...)}``, or with ``channels`` one ``(b, t, sum(channels), H, W)``
        tensor -> ``(b, t, num_tokens, emb_dim)``."""
        if self.channels is None:
            if not isinstance(x, Mapping):
                raise TypeError(
                    f"a ConcatEncoder over {list(self.part_names)} takes a dict keyed by part, "
                    f"got {type(x).__name__}; parts that are channel slices need channels"
                )
            latents = [self._part_latent(name, x) for name in self.part_names]
        else:
            if isinstance(x, Mapping):
                raise TypeError(
                    f"a ConcatEncoder over the channels {self.channels} takes one tensor, got a "
                    f"dict keyed by {list(x)}"
                )
            if x.shape[2] != sum(self.channels.values()):
                raise ValueError(
                    f"expected {sum(self.channels.values())} channels, got {x.shape[2]}"
                )
            inputs = list(x.split(list(self.channels.values()), dim=2))
            latents = [
                self.part_encoder(n)(i) for n, i in zip(self.part_names, inputs, strict=True)
            ]
        if len(latents) == 1:
            return latents[0]
        if self.fusion is Fusion.TOKEN:
            return torch.cat(latents, dim=2)
        return torch.cat([z.expand(-1, -1, self.num_tokens, -1) for z in latents], dim=3)

    def _part_latent(self, name: str, x: Mapping[str, Any]) -> torch.Tensor:
        """Part ``name`` of a dict input through its encoder, or for the ``visual`` part the
        input's frozen features through the part's ``encode_frozen`` when it carries them."""
        part = self.part_encoder(name)
        if name != Modality.VISUAL or FROZEN_FEATURES not in x:
            return part(x[name])
        encode_frozen = getattr(part, "encode_frozen", None)
        if encode_frozen is None:
            raise ValueError(
                f"{type(part).__name__} cannot read frozen features: it has no frozen part "
                "(a multi-view part needs one feature cache per view, which is not supported)"
            )
        return encode_frozen(x[FROZEN_FEATURES])

    def parts(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each part's latent out of a concatenated ``z``: under ``BROADCAST`` a one-token
        part's first token."""
        if self.fusion is Fusion.TOKEN:
            return {n: z[:, :, s] for n, s in self.part_slices.items()}
        return {
            n: z[:, :, :1, s] if self.counts[n] == 1 else z[..., s]
            for n, s in self.part_slices.items()
        }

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
        # one-token latents stay one token; any others carry every token
        tokens = max(v.shape[2] for v in views)
        return torch.cat([v.expand(-1, -1, tokens, -1) for v in views], dim=3)


def input_channels(encoder: Encoder) -> int | None:
    """The channel count ``encoder`` splits its input into, looking through a GridPool;
    None for an encoder that does not split channels (it takes what it is given)."""
    from jepa_agent.models.encoders.pool import GridPool  # pool.py imports this module

    while isinstance(encoder, GridPool):
        encoder = encoder.encoder
    if isinstance(encoder, ConcatEncoder) and encoder.channels is not None:
        return sum(encoder.channels.values())
    return None


def token_grids(encoder: Encoder) -> tuple[int, ...]:
    """The token count of each square token grid in ``encoder``'s latent, in token order;
    empty when its tokens are not such a layout. A :class:`ConcatEncoder` records its
    own (``grids``); any other encoder emits one grid when its token count is square (a
    patch grid, a :class:`~jepa_agent.models.encoders.GridPool`'s pooled grid, one
    token) and none otherwise."""
    if isinstance(encoder, ConcatEncoder):
        return encoder.grids
    side = math.isqrt(encoder.num_tokens)
    return (int(encoder.num_tokens),) if side * side == encoder.num_tokens else ()


def _split_layout(encoder: Encoder) -> dict[Modality, tuple[int, int]]:
    """``(tokens, width)`` per modality of ``encoder.split``: a ConcatEncoder's own record,
    or the whole latent of a one-modality encoder."""
    if isinstance(encoder, ConcatEncoder):
        return encoder.split_layout
    if len(encoder.modalities) == 1:
        return {encoder.modalities[0]: (int(encoder.num_tokens), int(encoder.emb_dim))}
    return {}  # another fused encoder: its split is its own
