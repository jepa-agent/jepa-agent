"""Datasets, preprocessing, and video IO.

Generic machinery lives here (``TrajDataset``/``TrajSlicerDataset``,
``Preprocessor``, transforms, video IO); per-environment dataset loaders live
under :mod:`jepa_agent.data.envs`, one module per env suite.
"""

from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.traj_dataset import (
    TrajDataset,
    TrajSlicerDataset,
    TrajSubset,
    get_train_val_sliced,
    random_split_traj,
    split_traj_datasets,
)
from jepa_agent.data.transforms import default_transform

__all__ = [
    "Preprocessor",
    "TrajDataset",
    "TrajSlicerDataset",
    "TrajSubset",
    "default_transform",
    "get_train_val_sliced",
    "random_split_traj",
    "split_traj_datasets",
]
