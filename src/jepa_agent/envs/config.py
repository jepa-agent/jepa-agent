"""Reusable environment definitions, separate from a planner or vector runtime."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from jepa_agent._serialization import metadata_digest, plain_metadata


@dataclass(frozen=True, kw_only=True)
class EnvConfig:
    """Constructor settings and sensor settings that give states their meaning.

    ``resolve`` fills constructor defaults from the registered factory without
    constructing a simulator. Save the resolved value to pin those defaults.
    Worker count, sync/async execution, planner and dataset settings live outside
    this config. A state vector plus episode params is a reset input, not a
    promise of an exact physics snapshot.
    """

    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    corruption: str | None = None
    corruption_level: float | None = None
    corruption_seed: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("An environment config needs a registered name")
        object.__setattr__(self, "kwargs", plain_metadata(self.kwargs))

    def to_dict(self) -> dict[str, Any]:
        return plain_metadata(
            dict(
                name=self.name,
                kwargs=self.kwargs,
                corruption=self.corruption,
                corruption_level=self.corruption_level,
                corruption_seed=self.corruption_seed,
            )
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EnvConfig":
        return cls(**dict(value))

    def resolve(self) -> "EnvConfig":
        from jepa_agent.envs.registration import resolve_env_kwargs

        config = self.to_dict()
        config["kwargs"] = resolve_env_kwargs(self.name, self.kwargs)
        if self.corruption is not None:
            from jepa_agent.envs.corruption import CORRUPTIONS

            if self.corruption not in CORRUPTIONS:
                raise ValueError(f"Unknown corruption '{self.corruption}'")
            if self.corruption_level is None:
                config["corruption_level"] = CORRUPTIONS[self.corruption][1]
        return self.from_dict(config)

    @property
    def digest(self) -> str:
        return metadata_digest(self.to_dict())

    def save(self, path: str | Path) -> None:
        """Save a standalone YAML, usable as ``env_config_path`` in planning."""
        OmegaConf.save(OmegaConf.create(self.to_dict()), path)

    @classmethod
    def load(cls, path: str | Path) -> "EnvConfig":
        config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if not isinstance(config, dict):
            raise ValueError(f"{path} must contain an environment config mapping")
        return cls.from_dict(plain_metadata(config))
