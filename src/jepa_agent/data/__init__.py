"""Datasets, preprocessing, and video IO.

Generic machinery lives here (``TrajDataset``/``TrajSlicerDataset``,
``Preprocessor``, transforms, video IO); per-environment dataset loaders live
under :mod:`jepa_agent.data.envs`, one module per env suite.
"""

from importlib import import_module
from typing import Any

from jepa_agent.data.trajectory import Trajectory

_TENSOR_EXPORTS = {
    "Preprocessor": "preprocessor",
    "TrajDataset": "traj_dataset",
    "TrajSlicerDataset": "traj_dataset",
    "TrajSubset": "traj_dataset",
    "get_train_val_sliced": "traj_dataset",
    "random_split_traj": "traj_dataset",
    "split_traj_datasets": "traj_dataset",
    "default_transform": "transforms",
}


def __getattr__(name: str) -> Any:
    """Keep portable trajectory IO usable without the optional training stack."""
    if name not in _TENSOR_EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"jepa_agent.data.{_TENSOR_EXPORTS[name]}"), name)
    globals()[name] = value
    return value


__all__ = [
    "Preprocessor",
    "TrajDataset",
    "TrajSlicerDataset",
    "TrajSubset",
    "Trajectory",
    "default_transform",
    "get_train_val_sliced",
    "random_split_traj",
    "split_traj_datasets",
]
