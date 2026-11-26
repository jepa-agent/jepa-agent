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

import inspect
import logging
from collections.abc import Mapping
from typing import Any

import hydra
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
        tensor = tensor if tensor.is_floating_point() else tensor.float()
        if tensor.ndim != 1 or tensor.numel() == 0 or not torch.isfinite(tensor).all():
            raise ValueError(f"norm_stats[{key!r}] must be a non-empty 1-D tensor of finite values")
        out[key] = tensor
    return out


def as_lists(stats: Mapping[str, torch.Tensor]) -> dict[str, list[float]]:
    """The statistics as JSON-ready lists of floats."""
    return {key: [float(v) for v in torch.as_tensor(stats[key]).flatten()] for key in STATS_KEYS}


def reduce_action_stats(stats: Mapping[str, Any], action_dim: int) -> NormStats:
    """Adapt packed action statistics to the loaded data's action width.

    Every packed move must use exactly the same mean and std. Averaging
    different statistics would change the model's inputs. Same-width statistics
    and all state/proprio statistics retain their values.
    """
    out = as_tensors(stats)
    if action_dim < 1:
        raise ValueError("action_dim must be positive")
    for key in ("action_mean", "action_std"):
        value = out[key]
        if value.numel() % action_dim:
            raise ValueError(
                f"norm_stats[{key!r}] width {value.numel()} cannot be reduced to "
                f"one raw move of width {action_dim}: expected a multiple of that width"
            )
        moves = value.reshape(-1, action_dim)
        if not torch.equal(moves, moves[:1].expand_as(moves)):
            raise ValueError(
                f"norm_stats[{key!r}] cannot be reduced to one raw move of width "
                f"{action_dim}: packed moves have different statistics"
            )
        out[key] = moves[0].clone()
    return out


def resolve_stats(
    computed: NormStats | None, provided: Mapping[str, Any] | None, where: str
) -> NormStats:
    """The statistics a factory applies: ``provided`` (a checkpoint's) when
    given, else ``computed`` (the training split's). Logs a warning when the two
    disagree, which means the data under the run is not the data it started on.
    ``computed`` is None when the run normalizes nothing: the checkpoint's are
    adopted as they are (identity for a run that trained raw)."""
    if provided is None:
        if computed is None:
            raise ValueError(f"{where}: no statistics to normalize with")
        return computed
    adopted = as_tensors(provided)
    if computed is None:
        return adopted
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


def normalizes(dataset_cfg: Mapping[str, Any]) -> bool:
    """Whether the dataset node normalizes: its ``normalize_action`` when set,
    else the default of the factory its ``_target_`` names (the collection,
    DMC and PushT factories default to True). A factory that only forwards
    ``**kwargs`` (the Meta-World, ManiSkill, OGBench and Isaac Lab wrappers
    around the collection factory) counts as normalizing, the safe side: the
    gate then asks for ``stats_from`` rather than rescaling silently."""
    value = dataset_cfg.get("normalize_action")
    if value is not None:
        return bool(value)
    target = dataset_cfg.get("_target_")
    if not isinstance(target, str):
        return False
    try:
        parameters = inspect.signature(hydra.utils.get_method(target)).parameters
    except (ImportError, ValueError, TypeError):
        return False
    if "normalize_action" in parameters:
        default = parameters["normalize_action"].default
        return default is not inspect.Parameter.empty and bool(default)
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def require_stats_source(
    norm_stats: Mapping[str, Any] | None, dataset_cfg: Mapping[str, Any], ckpt: str
) -> None:
    """Refuse to scale a normalized dataset for a checkpoint that recorded no
    statistics unless the config says which rule it trained under. Such a
    checkpoint predates recorded statistics; recomputing under the current
    default would change the model's inputs silently. ``stats_from`` names the
    rule (``train_val``, or ``constants`` for PushT; ``train`` opts into the new
    one), set with ``+dataset.stats_from=...`` since the dataset configs omit it."""
    if norm_stats is not None or not normalizes(dataset_cfg):
        return
    if dataset_cfg.get("stats_from") is None:
        raise ValueError(
            f"{ckpt} records no normalization statistics (it trained before they were "
            "saved), so the loader cannot know which rule it trained under. Pass "
            "+dataset.stats_from=train_val (PushT: constants) to reproduce the old rule, "
            "or +dataset.stats_from=train to scale under the current one."
        )
    log.warning(
        "%s records no normalization statistics; normalizing with stats_from=%s",
        ckpt,
        dataset_cfg["stats_from"],
    )
