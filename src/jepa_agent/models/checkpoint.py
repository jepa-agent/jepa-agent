"""Checkpoint format v1: per-component state_dicts + a config snapshot.

Never pickled modules — payloads are ``torch.load(weights_only=True)``-safe
(tensors, strings, and primitives only; the config travels as a YAML string).
Per-component state_dicts (rather than one flat model state_dict) keep components
independently reusable (e.g. loading a pretrained decoder alone).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

import jepa_agent
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.jepa_wm import JEPAWorldModel

FORMAT_VERSION = 1

#: JEPAWorldModel submodules checkpointed by name, when present.
COMPONENTS = (
    "encoder",
    "predictor",
    "decoder",
    "action_encoder",
    "proprio_encoder",
    "regularizers",
    "target",
)


@dataclass
class Checkpoint:
    config: DictConfig
    """Resolved ``model`` config node, sufficient for :func:`build_jepa_wm`."""

    state_dicts: dict[str, dict[str, torch.Tensor]]
    action_dim: int
    proprio_dim: int
    optim_state_dicts: dict[str, dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _component_state_dicts(model: JEPAWorldModel) -> dict[str, dict[str, torch.Tensor]]:
    state_dicts = {}
    for name in COMPONENTS:
        module = getattr(model, name, None)
        if isinstance(module, torch.nn.Module):
            sd = module.state_dict()
            if sd:
                state_dicts[name] = sd
    return state_dicts


def save_checkpoint(
    path: str | Path,
    model: JEPAWorldModel,
    *,
    config: DictConfig,
    action_dim: int,
    proprio_dim: int,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Write a v1 checkpoint.

    Args:
        config: the resolved ``model`` config node used to build ``model``.
        action_dim/proprio_dim: raw data dims, needed to rebuild the model.
        optimizers: per-component optimizers (resume only).
        meta: free-form metadata (epoch, wandb run id, ...) — primitives only.
    """
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "jepa_agent_version": jepa_agent.__version__,
        "config_yaml": OmegaConf.to_yaml(config, resolve=True),
        "action_dim": int(action_dim),
        "proprio_dim": int(proprio_dim),
        "state_dicts": _component_state_dicts(model),
        "optim_state_dicts": (
            {name: opt.state_dict() for name, opt in optimizers.items()} if optimizers else None
        ),
        "meta": dict(meta or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Checkpoint:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={version!r} (expected {FORMAT_VERSION})"
        )
    config = OmegaConf.create(payload["config_yaml"])
    assert isinstance(config, DictConfig)
    return Checkpoint(
        config=config,
        state_dicts=payload["state_dicts"],
        action_dim=payload["action_dim"],
        proprio_dim=payload["proprio_dim"],
        optim_state_dicts=payload.get("optim_state_dicts"),
        meta=payload.get("meta", {}),
    )


def load_jepa_wm(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[JEPAWorldModel, Checkpoint]:
    """Rebuild the model from the stored config and load every component strictly."""
    ckpt = load_checkpoint(path)
    model = build_jepa_wm(ckpt.config, action_dim=ckpt.action_dim, proprio_dim=ckpt.proprio_dim)
    for name, state_dict in ckpt.state_dicts.items():
        module = getattr(model, name, None)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(f"Checkpoint has state for '{name}' but the built model does not")
        module.load_state_dict(state_dict, strict=True)
    return model.to(device), ckpt
