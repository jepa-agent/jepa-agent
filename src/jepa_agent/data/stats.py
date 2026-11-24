"""Normalization statistics: the training split's, carried by the checkpoint.

Every loader factory computes the per-dimension mean and std of actions,
states and proprio over its training split (``stats_from="train"``) and
normalizes both splits with them. The trainer saves the statistics in every
checkpoint; planning, resume and the decoder probe hand them back to the
factory as ``norm_stats``, which then adopts them instead of its own and
warns when the two disagree (the data changed under the run). The model never
sees the statistics; it consumes normalized inputs.

``stats_from="train_val"`` reduces over both splits together, the rule
checkpoints from before this convention trained under; pass it on the dataset
config when planning one of those.
"""

import logging
from collections.abc import Mapping
from typing import Any

import torch

from jepa_agent.hub import NORM_STATS_KEYS

log = logging.getLogger(__name__)

#: the six tensors every dataset and stats stub exposes, in a fixed order
STATS_KEYS = NORM_STATS_KEYS
#: ``(kind, attribute)`` of the three normalized quantities
STATS_KINDS = (("action", "actions"), ("state", "states"), ("proprio", "proprios"))
#: which splits the statistics reduce over
STATS_SOURCES = ("train", "train_val")

NormStats = dict[str, torch.Tensor]


def check_stats_source(stats_from: str, allowed: tuple[str, ...] = STATS_SOURCES) -> None:
    if stats_from not in allowed:
        raise ValueError(f"stats_from must be one of {allowed}, got {stats_from!r}")


def stats_of(dset: Any) -> NormStats:
    """The six statistics a dataset (or stats stub) carries, as one mapping."""
    return {key: torch.as_tensor(getattr(dset, key)).detach().clone() for key in STATS_KEYS}


def by_kind(stats: Mapping[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{action: (mean, std), state: ..., proprio: ...}`` for ``set_normalization_stats``."""
    return {kind: (stats[f"{kind}_mean"], stats[f"{kind}_std"]) for kind, _ in STATS_KINDS}


def identity_stats(action_dim: int, state_dim: int, proprio_dim: int) -> NormStats:
    """Mean 0, std 1 per dimension: normalization off."""
    return {
        "action_mean": torch.zeros(action_dim),
        "action_std": torch.ones(action_dim),
        "state_mean": torch.zeros(state_dim),
        "state_std": torch.ones(state_dim),
        "proprio_mean": torch.zeros(proprio_dim),
        "proprio_std": torch.ones(proprio_dim),
    }


def as_tensors(stats: Mapping[str, Any]) -> NormStats:
    """A statistics mapping from a checkpoint, an export's JSON or a config as
    float tensors, every key present. Tensors keep their dtype; lists become
    float32."""
    missing = [key for key in STATS_KEYS if key not in stats]
    if missing:
        raise ValueError(f"norm_stats is missing {missing}")
    out = {}
    for key in STATS_KEYS:
        value = stats[key]
        tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.tensor(value)
        out[key] = tensor if tensor.is_floating_point() else tensor.float()
    return out


def as_lists(stats: Mapping[str, torch.Tensor]) -> dict[str, list[float]]:
    """The statistics as JSON-ready lists of floats."""
    return {key: [float(v) for v in torch.as_tensor(stats[key]).flatten()] for key in STATS_KEYS}


def resolve_stats(computed: NormStats, provided: Mapping[str, Any] | None, where: str) -> NormStats:
    """The statistics a factory applies: ``provided`` (a checkpoint's) when
    given, else ``computed`` (the training split's). Logs a warning when the two
    disagree, which means the data under the run is not the data it started on."""
    if provided is None:
        return computed
    adopted = as_tensors(provided)
    for key in STATS_KEYS:
        # applied in the data's precision (DMC keeps float64 states)
        have = adopted[key] = adopted[key].to(computed[key].dtype)
        want = computed[key]
        if have.shape != want.shape:
            raise ValueError(
                f"{where}: norm_stats[{key!r}] has shape {tuple(have.shape)}, the data "
                f"{tuple(want.shape)}"
            )
        if not torch.allclose(have, want, rtol=1e-4, atol=1e-6):
            log.warning(
                "%s: the checkpoint's %s differs from the training split's "
                "(checkpoint %s, data %s); normalizing with the checkpoint's",
                where,
                key,
                have.tolist(),
                want.tolist(),
            )
    return adopted
