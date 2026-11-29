"""Checkpoint format v2: per-component state_dicts + a config snapshot.

Never pickled modules — payloads are ``torch.load(weights_only=True)``-safe
(tensors, strings, and primitives only; the config travels as a YAML string).
Per-component state_dicts (rather than one flat model state_dict) keep components
independently reusable (e.g. loading a pretrained decoder or encoder alone).

Checkpoints carry a ``kind`` naming the model family; :data:`MODEL_KINDS` maps
each kind to its builder and component list, and :func:`load_model` rebuilds
any kind from the stored config. A checkpoint without a ``kind`` is a world
model.

Format v1 checkpoints (the pre-refactor layout: separate ``proprio_encoder``,
a top-level ``decoder``, ``conditioning``/``target``/``regularizers`` config
nodes) are upgraded on load: weights are shape-identical, so the upgrade is a
key remap plus a config rewrite (:func:`upgrade_v1`). Only world-model
checkpoints have a v1 layout: the ``tdmpc2`` kind was born at v2.
"""

import copy
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf, open_dict

import jepa_agent
from jepa_agent.data.stats import as_tensors
from jepa_agent.models.base import WorldModel
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.models.tdmpc2 import build_tdmpc2

log = logging.getLogger(__name__)

FORMAT_VERSION = 2

#: The run directory's resume point: the trainers rewrite it at every checkpoint save.
LATEST_CKPT = "checkpoints/model_latest.pt"

#: JEPAWorldModel submodules checkpointed by name, when they hold state.
COMPONENTS = ("encoder", "action_encoder", "predictor", "heads", "objective")

#: TDMPC2 submodules checkpointed by name; ``heads`` only when a decoder probe was fitted.
TDMPC2_COMPONENTS = ("encoder", "predictor", "reward_head", "qs", "target_qs", "policy", "heads")


@dataclass(frozen=True)
class ModelKind:
    """One model family: how to rebuild it and which submodules to checkpoint."""

    build: Callable[[Any, int, int], WorldModel]  # (config, action_dim, proprio_dim)
    components: tuple[str, ...]


MODEL_KINDS: dict[str, ModelKind] = {
    "world_model": ModelKind(
        build=lambda cfg, action_dim, proprio_dim: build_jepa_wm(
            cfg, action_dim=action_dim, proprio_dim=proprio_dim
        ),
        components=COMPONENTS,
    ),
    "tdmpc2": ModelKind(build=build_tdmpc2, components=TDMPC2_COMPONENTS),
}


@dataclass
class Checkpoint:
    config: DictConfig
    """Resolved ``model`` config node, sufficient for the kind's builder."""

    state_dicts: dict[str, dict[str, torch.Tensor]]
    action_dim: int
    proprio_dim: int
    optim_state_dicts: dict[str, dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    kind: str = "world_model"
    jepa_agent_version: str | None = None
    norm_stats: dict[str, torch.Tensor] | None = None
    """The training split's normalization statistics the run trained under
    (:mod:`jepa_agent.data.stats`); None for checkpoints from before they were
    recorded."""


def _component_state_dicts(
    model: torch.nn.Module, components: tuple[str, ...]
) -> dict[str, dict[str, torch.Tensor]]:
    state_dicts = {}
    for name in components:
        module = getattr(model, name, None)
        if isinstance(module, torch.nn.Module):
            sd = module.state_dict()
            if sd:
                state_dicts[name] = sd
    return state_dicts


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    config: DictConfig,
    action_dim: int,
    proprio_dim: int,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    meta: dict[str, Any] | None = None,
    kind: str = "world_model",
    norm_stats: Mapping[str, Any] | None = None,
) -> None:
    """Write a checkpoint in the current format.

    Args:
        config: the resolved ``model`` config node used to build ``model``.
        action_dim/proprio_dim: raw data dims, needed to rebuild the model.
        optimizers: per-component optimizers (resume only).
        meta: free-form metadata (epoch, wandb run id, ...) — primitives only.
        kind: the model family (a :data:`MODEL_KINDS` key).
        norm_stats: the normalization statistics the data was scaled with
            (the six :data:`jepa_agent.data.stats.STATS_KEYS` tensors), read
            back at planning, resume and decoder probing.
    """
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "jepa_agent_version": jepa_agent.__version__,
        "kind": kind,
        "config_yaml": OmegaConf.to_yaml(config, resolve=True),
        "action_dim": int(action_dim),
        "proprio_dim": int(proprio_dim),
        "state_dicts": _component_state_dicts(model, MODEL_KINDS[kind].components),
        "optim_state_dicts": (
            {name: opt.state_dict() for name, opt in optimizers.items()} if optimizers else None
        ),
        "meta": dict(meta or {}),
        "norm_stats": as_tensors(norm_stats) if norm_stats is not None else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside and swapped in, so a killed save never leaves a truncated file.
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Checkpoint:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    version = payload.get("format_version")
    kind = payload.get("kind", "world_model")
    if version == 1:
        log.info("Upgrading format v1 checkpoint %s", path)
        payload = upgrade_v1(payload)
        version = 2
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={version!r} (expected {FORMAT_VERSION})"
        )
    raw = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]))
    container = cast(dict[str, Any], raw)
    if kind == "world_model":
        container["encoder"] = normalize_encoder_config(container["encoder"])
    config = OmegaConf.create(container)
    assert isinstance(config, DictConfig)
    return Checkpoint(
        config=config,
        state_dicts=payload["state_dicts"],
        action_dim=payload["action_dim"],
        proprio_dim=payload["proprio_dim"],
        optim_state_dicts=payload.get("optim_state_dicts"),
        meta=payload.get("meta", {}),
        kind=kind,
        jepa_agent_version=payload.get("jepa_agent_version"),
        norm_stats=as_tensors(stats) if (stats := payload.get("norm_stats")) is not None else None,
    )


_PROJECTOR_NORM_STACKS = {"batch_norm_layers", "layer_norm_layers"}


def _is_projector_norm_key(key: str) -> bool:
    parts = key.split(".")
    return "projector" in parts and bool(_PROJECTOR_NORM_STACKS & set(parts))


def load_component_state(module: torch.nn.Module, state_dict: Mapping[str, Any]) -> None:
    """``load_state_dict(strict=True)`` minus one known leftover.

    ``ChannelProjector`` used to build both a BatchNorm and a LayerNorm stack and
    use one; checkpoints saved then carry the unused stack too. Its keys are
    dropped when the module has no such stack; every other key stays strict.
    """
    own = module.state_dict().keys()
    kept = {k: v for k, v in state_dict.items() if k in own or not _is_projector_norm_key(k)}
    module.load_state_dict(kept, strict=True)


def rebuild_model(ckpt: Checkpoint) -> WorldModel:
    """The model a checkpoint describes, of any kind, every component loaded strictly.

    Shared by loading and exporting, so what an export holds is exactly what
    :func:`load_model` builds.
    """
    if ckpt.kind not in MODEL_KINDS:
        raise ValueError(f"Unknown checkpoint kind {ckpt.kind!r}; known: {sorted(MODEL_KINDS)}")
    if ckpt.kind == "world_model":
        _declare_legacy_id_heads(ckpt)
    model = MODEL_KINDS[ckpt.kind].build(ckpt.config, ckpt.action_dim, ckpt.proprio_dim)
    for name, state_dict in ckpt.state_dicts.items():
        module = getattr(model, name, None)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(f"Checkpoint has state for '{name}' but the built model does not")
        load_component_state(module, state_dict)
    return model


def _declare_legacy_id_heads(ckpt: Checkpoint) -> None:
    """Before ID heads were declared under ``heads``, only the loss recorded their
    width. Declare such a head (width from the saved weights) so old runs and
    exports rebuild; configs without an ID loss are left untouched."""
    losses = OmegaConf.select(ckpt.config, "objective.losses") or {}
    names = [
        n
        for n, t in losses.items()
        if isinstance(t, Mapping)
        and _class_name(str(t.get("_target_", ""))) == "InverseDynamicsMSE"
    ]
    if not names:
        return
    config = copy.deepcopy(ckpt.config)
    with open_dict(config):
        for n in names:
            term = config.objective.losses[n]
            width = term.pop("hidden_dim", 512)
            head = term.get("head", "inverse_dynamics")
            if not config.get("heads"):
                config.heads = {}
            if not config.heads.get(head):
                weight = ckpt.state_dicts.get("heads", {}).get(f"{head}.mlp.0.weight")
                config.heads[head] = {
                    "_target_": "jepa_agent.models.heads.InverseDynamicsHead",
                    "hidden_dim": int(weight.shape[0]) if weight is not None else width,
                }
    ckpt.config = config


def load_model(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[WorldModel, Checkpoint]:
    """Rebuild a model of any kind from the stored config and load every
    component strictly.

    ``path`` is a checkpoint file or an export directory (``model.safetensors`` +
    ``config.json``, :mod:`jepa_agent.models.export`), either given directly or
    as an ``hf://<org>/<name>[@<revision>]`` model repo, resolved to its
    snapshot (:func:`jepa_agent.hub.resolve_model_path`). An export is
    verified against the sha256 its ``config.json`` records — an ``hf://``
    one under the same check :func:`jepa_agent.hub.fetch_model` applies, a
    local one from before the map existed without one — and its model config
    validated (:func:`jepa_agent.hub.check_model_config`: a config changed
    after its weights were recorded can otherwise name code to run) before
    anything is built. A checkpoint file is a file only our trainer writes,
    whose config records what it built, and loads without either.
    """
    # imported here: export reads checkpoints, so the module-level import would cycle
    from jepa_agent.hub import is_hub_path, resolve_model_path, verify_model_export
    from jepa_agent.models.export import is_export_dir, load_export

    local = resolve_model_path(path)
    if is_export_dir(local):
        verify_model_export(local, str(path), require_digests=is_hub_path(path))
        ckpt = load_export(local)
    else:
        ckpt = load_checkpoint(local)
    return rebuild_model(ckpt).to(device), ckpt


def load_jepa_wm(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[JEPAWorldModel, Checkpoint]:
    """:func:`load_model` for checkpoints known to hold a JEPA world model."""
    model, ckpt = load_model(path, device)
    if not isinstance(model, JEPAWorldModel):
        raise ValueError(f"Expected a world_model checkpoint, got kind {ckpt.kind!r}")
    return model, ckpt


# -- format v1 upgrade --------------------------------------------------------

_V1_CONDITIONING_TO_FUSION = {"FeatureConcat": "broadcast", "TokenConcat": "token"}
_V1_TARGET_TO_MODE = {"StopGradTarget": "stop-grad", "OnlineTarget": "online"}
_V1_DECODER_TARGETS = {
    "jepa_agent.models.decoders.VQVAE": "jepa_agent.models.VQVAEDecoder",
    "jepa_agent.models.decoders.vqvae.VQVAE": "jepa_agent.models.VQVAEDecoder",
    "jepa_agent.models.decoders.TransposedConvDecoder": "jepa_agent.models.TransposedConvDecoder",
    "jepa_agent.models.decoders.transposed_conv.TransposedConvDecoder": (
        "jepa_agent.models.TransposedConvDecoder"
    ),
}
_V1_AGG_HEADS = {
    "mean": "jepa_agent.models.AvgPoolHead",
    "flatten": "jepa_agent.models.FlattenPoolHead",
    "mlp": "jepa_agent.models.MLPPoolHead",
}
_V1_ENCODER_AGG_KEYS = ("agg_type", "agg_out_dim", "agg_mlp_hidden_dim")
_LOSSES = "jepa_agent.models.objectives"


def _class_name(target: str) -> str:
    return target.rsplit(".", 1)[-1]


_PROJECTED_DINO = "jepa_agent.models.encoders.ProjectedDinoV2Encoder"


def normalize_encoder_config(encoder: dict[str, Any]) -> dict[str, Any]:
    """Map the pre-split DINO encoder config onto the split classes.

    Older configs selected the projector twice on ``DinoV2Encoder``: a string
    (``projector: channel|global|none``) plus a ``projector_config`` node. Those
    become ``ProjectedDinoV2Encoder`` with the node under ``projector``, or the
    plain ``DinoV2Encoder`` without either key. Idempotent on current configs.
    """
    enc = dict(encoder)
    if _class_name(str(enc.get("_target_", ""))) != "DinoV2Encoder":
        return enc
    kind = enc.get("projector")
    if not isinstance(kind, str):  # already the split layout (or no projector at all)
        return enc
    del enc["projector"]
    node = enc.pop("projector_config", None)
    if kind != "none":
        enc["_target_"] = _PROJECTED_DINO
        enc["projector"] = node
        enc.pop("feature_key", None)  # projected encoders always use the patch tokens
    return enc


def _v1_agg_head(encoder: dict[str, Any], image_size: int) -> dict[str, Any]:
    """The pooling head a v1 ``aggcos`` curvature reached through ``encoder.agg``."""
    agg_type = encoder.get("agg_type", "flatten")
    target = _V1_AGG_HEADS.get(agg_type)
    if target is None:
        raise ValueError(f"Cannot upgrade v1 checkpoint: unknown encoder agg_type {agg_type!r}")
    if agg_type != "mlp":
        return {"_target_": target}
    projector_cfg = encoder.get("projector_config") or {}
    if not projector_cfg and isinstance(encoder.get("projector"), dict):
        projector_cfg = encoder["projector"]
    in_dim = projector_cfg.get("out_dim") or encoder.get("dim") or 384
    return {
        "_target_": target,
        "num_tokens": (image_size // 16) ** 2,
        "in_dim": int(in_dim),
        "out_dim": int(encoder.get("agg_out_dim") or in_dim),
        "hidden_dim": encoder.get("agg_mlp_hidden_dim"),
    }


def upgrade_v1_config(old: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a v1 ``model`` config node into the v2 layout."""
    if old.get("predictor") is None:
        raise ValueError(
            "Cannot upgrade v1 checkpoint: decoder-only models (no predictor) are unsupported"
        )
    conditioning = old.get("conditioning") or {}
    fusion = _V1_CONDITIONING_TO_FUSION[_class_name(conditioning["_target_"])]
    if (repeat := int(conditioning.get("num_proprio_repeat", 1))) != 1:
        # v2 no longer repeats the proprio embedding, so the predictor width would differ
        raise ValueError(f"Cannot upgrade v1 checkpoint: num_proprio_repeat={repeat}")
    target_mode = _V1_TARGET_TO_MODE[_class_name((old.get("target") or {})["_target_"])]
    image_size = int(old["image_size"])

    encoder = normalize_encoder_config(
        {k: v for k, v in dict(old["encoder"]).items() if k not in _V1_ENCODER_AGG_KEYS}
    )
    if _class_name(encoder["_target_"]).endswith("DinoV2Encoder"):
        encoder["image_size"] = image_size

    predictor = dict(old["predictor"])
    predictor.update(
        num_hist=int(old["num_hist"]),
        num_pred=int(old["num_pred"]),
        fusion=fusion,
        num_action_repeat=int(conditioning.get("num_action_repeat", 1)),
    )

    heads: dict[str, Any] = {}
    losses: dict[str, Any] = {
        "pred_mse": {"_target_": f"{_LOSSES}.PredMSE", "target": target_mode, "weight": 1.0}
    }
    if old.get("decoder") is not None:
        decoder = {
            k: v
            for k, v in dict(old["decoder"]).items()
            if k not in ("quantize", "n_embed", "decay")
        }
        decoder["_target_"] = _V1_DECODER_TARGETS.get(decoder["_target_"], decoder["_target_"])
        decoder["trainable"] = bool(old.get("train_decoder", True))
        heads["decoder"] = decoder
        losses["recon_mse"] = {"_target_": f"{_LOSSES}.ReconMSE", "source": "z", "weight": 1.0}
        losses["pred_recon_mse"] = {
            "_target_": f"{_LOSSES}.ReconMSE",
            "source": "z_pred",
            "weight": 0.0,
        }
    for name, reg in (old.get("regularizers") or {}).items():
        kind = _class_name(reg["_target_"])
        if kind == "VICReg":
            losses["var"] = {
                "_target_": f"{_LOSSES}.Var",
                "weight": float(reg.get("std_coeff", 10.0)),
            }
            losses["covar"] = {
                "_target_": f"{_LOSSES}.Covar",
                "weight": float(reg.get("cov_coeff", 1.0)),
            }
        elif kind == "Curvature":
            curv: dict[str, Any] = {"_target_": f"{_LOSSES}.Curv", "weight": float(reg["weight"])}
            if reg.get("mode") == "aggcos":
                heads["agg"] = _v1_agg_head(dict(old["encoder"]), image_size)
                curv["head"] = "agg"
            losses["curv"] = curv
        else:
            raise ValueError(f"Cannot upgrade v1 checkpoint: unknown regularizer {name!r} ({kind})")

    return {
        "encoder": encoder,
        "predictor": predictor,
        "action_encoder": dict(old["action_encoder"]),
        "proprio_encoder": (
            None if old.get("proprio_encoder") is None else dict(old["proprio_encoder"])
        ),
        "heads": heads,
        "objective": {"_target_": f"{_LOSSES}.Objective", "losses": losses},
        "image_size": image_size,
        "fusion": fusion,
        "action_emb_dim": int(old["action_emb_dim"]),
        "proprio_emb_dim": int(old["proprio_emb_dim"]),
        "train_encoder": bool(old.get("train_encoder", True)),
        # v1 stepped the action encoder together with the predictor
        "train_action_encoder": bool(old.get("train_predictor", True)),
        "train_predictor": bool(old.get("train_predictor", True)),
    }


def upgrade_v1_state_dicts(
    old: dict[str, dict[str, torch.Tensor]], *, has_agg_head: bool
) -> dict[str, dict[str, torch.Tensor]]:
    """Remap v1 component state dicts onto the v2 module tree.

    Weights are shape-identical; only prefixes move. The VQ codebook buffers
    are dropped (the quantizer is gone), and so are the encoder's pooling head
    weights unless the upgraded config gives them an ``agg`` head.
    """
    new: dict[str, dict[str, torch.Tensor]] = {}
    encoder: dict[str, torch.Tensor] = {}
    heads: dict[str, torch.Tensor] = {}
    for key, value in old.get("encoder", {}).items():
        if key.startswith("agg_mlp."):
            if has_agg_head:
                heads["agg.mlp." + key[len("agg_mlp.") :]] = value
        elif key.startswith("agg_post_norm."):
            if has_agg_head:
                heads["agg.norm." + key[len("agg_post_norm.") :]] = value
        else:
            encoder["visual." + key] = value
    for key, value in old.get("proprio_encoder", {}).items():
        encoder["proprio." + key] = value
    for key, value in old.get("decoder", {}).items():
        if not key.startswith("quantize_b."):
            heads["decoder." + key] = value
    if encoder:
        new["encoder"] = encoder
    if heads:
        new["heads"] = heads
    for name in ("action_encoder", "predictor"):
        if name in old:
            new[name] = dict(old[name])
    return new


def upgrade_v1(payload: dict[str, Any]) -> dict[str, Any]:
    """A v1 payload -> the equivalent v2 payload (config and state dicts)."""
    kind = payload.get("kind", "world_model")
    if kind != "world_model":
        raise ValueError(f"Cannot upgrade v1 checkpoint of kind {kind!r}")
    old_cfg = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]), resolve=True)
    new_cfg = upgrade_v1_config(cast(dict[str, Any], old_cfg))
    new_state = upgrade_v1_state_dicts(
        payload["state_dicts"], has_agg_head="agg" in new_cfg["heads"]
    )
    optim = payload.get("optim_state_dicts")
    if optim is not None:
        # v1 stepped the action and proprio tokenizers together; that state
        # cannot be split over the two groups they have now, so it is dropped.
        optim = {
            name: state
            for name, state in optim.items()
            if name in ("encoder", "predictor", "decoder")
        }
    return {
        **payload,
        "format_version": 2,
        "config_yaml": OmegaConf.to_yaml(OmegaConf.create(new_cfg)),
        "state_dicts": new_state,
        "optim_state_dicts": optim,
    }
