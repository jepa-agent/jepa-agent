"""Shared modality names and raw observations, independent of models and simulators."""

from enum import StrEnum

import numpy as np


class Modality(StrEnum):
    """Observation and latent channels, serialized by their string values."""

    VISUAL = "visual"
    PROPRIO = "proprio"
    ACTION = "action"


ObsDict = dict[Modality, np.ndarray]
"""Raw observations keyed by modality; images have trailing HWC dimensions."""
