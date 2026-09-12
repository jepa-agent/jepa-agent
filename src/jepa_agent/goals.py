"""Agent-visible goals, independent of models, agents, and simulators."""

from dataclasses import dataclass

import numpy as np

from jepa_agent._serialization import numeric_array
from jepa_agent.modalities import Modality, ObsDict


class Goal:
    """Marker base for goal formats; agents reject formats they do not support."""

    def select(self, episode_idx: np.ndarray) -> "Goal":
        """Select live batch rows; a shared instruction applies to every row."""
        return self


@dataclass(frozen=True)
class ObsGoal(Goal):
    """Reach the supplied raw observations, shaped (B, 1, ...) per modality."""

    obs: ObsDict

    def __post_init__(self) -> None:
        obs = {
            Modality(key): numeric_array(value, name=f"goal.obs.{key}")
            for key, value in self.obs.items()
        }
        if not obs:
            raise ValueError("An observation goal needs at least one modality")
        shape = next(iter(obs.values())).shape[:2]
        if len(shape) != 2 or shape[0] == 0 or shape[1] != 1:
            raise ValueError("Goal observations must have leading shape (B, 1)")
        if any(value.shape[:2] != shape for value in obs.values()):
            raise ValueError("Goal observation modalities must share the same batch shape")
        object.__setattr__(self, "obs", obs)

    def select(self, episode_idx: np.ndarray) -> "ObsGoal":
        return ObsGoal({key: value[episode_idx] for key, value in self.obs.items()})


@dataclass(frozen=True)
class TextGoal(Goal):
    """A natural-language instruction shared by the episode batch."""

    text: str
