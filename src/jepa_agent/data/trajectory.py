"""Recorded trajectories: no task, simulator, model, or tensor framework required."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from jepa_agent._serialization import numeric_array, plain_metadata
from jepa_agent.modalities import Modality, ObsDict


@dataclass(frozen=True, kw_only=True)
class Trajectory:
    """One recorded episode in environment units, at the environment stride.

    ``actions[t]`` acts on ``observations[t]`` and produces ``observations[t+1]``.
    Observations have T+1 frames; actions have T rows. States, when available,
    also have T+1 rows. Images use the environment's HWC pixel convention, with
    no training transforms. ``params`` records episode context such as layout
    or object shape. Shared collection provenance can live alongside the files;
    reading a trajectory never requires an environment config or simulator.
    """

    observations: ObsDict
    actions: np.ndarray
    states: np.ndarray | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        actions = numeric_array(self.actions, name="actions")
        if actions.ndim != 2:
            raise ValueError("Trajectory actions must have shape (T, action_dim)")
        object.__setattr__(self, "actions", actions)
        frames = len(actions) + 1
        observations = {
            Modality(key): numeric_array(value, name=f"observations.{key}")
            for key, value in self.observations.items()
        }
        if not observations or any(value.shape[:1] != (frames,) for value in observations.values()):
            raise ValueError("Every observation channel must contain T+1 frames")
        object.__setattr__(self, "observations", observations)
        if self.states is not None:
            states = numeric_array(self.states, name="states")
            if states.ndim != 2 or len(states) != frames:
                raise ValueError("Trajectory states must have shape (T+1, state_dim)")
            object.__setattr__(self, "states", states)
        object.__setattr__(self, "params", plain_metadata(self.params))

    def select(self, start: int, goal: int) -> "Trajectory":
        """The inclusive frame interval [start, goal] and its connecting actions."""
        if not 0 <= start < goal <= len(self.actions):
            raise ValueError(
                f"Require 0 <= start < goal <= {len(self.actions)}, got {start}, {goal}"
            )
        return Trajectory(
            observations={key: value[start : goal + 1] for key, value in self.observations.items()},
            actions=self.actions[start:goal],
            states=None if self.states is None else self.states[start : goal + 1],
            params=self.params,
        )

    def save(self, path: str | Path) -> None:
        """Save a versioned numeric NPZ; no goals, env instances, or pickle."""
        arrays: dict[str, Any] = {
            f"obs.{key.value}": value for key, value in self.observations.items()
        }
        arrays["actions"] = self.actions
        if self.states is not None:
            arrays["states"] = self.states
        np.savez(path, meta=json.dumps({"version": 1, "params": self.params}), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("version") != 1:
                raise ValueError(f"Unsupported trajectory format in {path}")
            return cls(
                observations={
                    Modality(key.removeprefix("obs.")): data[key]
                    for key in data.files
                    if key.startswith("obs.")
                },
                actions=data["actions"],
                states=data["states"] if "states" in data.files else None,
                params=meta["params"],
            )
