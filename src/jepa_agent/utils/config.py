"""OmegaConf helpers."""

from typing import Any

from omegaconf import DictConfig, OmegaConf


def cfg_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Resolve a config to a plain dict, joining top-level lists into csv strings
    so wandb config tables stay flat."""
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(cfg_dict, dict)
    for key in cfg_dict:
        if isinstance(cfg_dict[key], list):
            cfg_dict[key] = ",".join(str(v) for v in cfg_dict[key])
    return cfg_dict  # type: ignore[return-value]
