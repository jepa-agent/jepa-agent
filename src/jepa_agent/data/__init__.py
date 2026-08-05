"""Datasets, preprocessing, and video IO.

Concrete dataset loaders (PushT today; more suites per docs/roadmap.md) build on
``TrajDataset``/``TrajSlicerDataset``, which assume nothing about on-disk format.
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
