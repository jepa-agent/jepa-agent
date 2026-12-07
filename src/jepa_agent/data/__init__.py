"""Datasets, preprocessing, and video IO.

Generic machinery lives here (``TrajDataset``/``TrajSlicerDataset``,
``Preprocessor``, transforms, video IO); per-environment dataset loaders live
under :mod:`jepa_agent.data.envs`, one module per env suite.

The names below resolve on first use, so a collector under :mod:`jepa_agent.data.envs`
that writes raw tensors starts without the ``train`` extra (einops).
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

#: public name -> defining module
_PUBLIC = {
    "Preprocessor": "jepa_agent.data.preprocessor",
    "TrajDataset": "jepa_agent.data.traj_dataset",
    "TrajSlicerDataset": "jepa_agent.data.traj_dataset",
    "TrajSubset": "jepa_agent.data.traj_dataset",
    "default_transform": "jepa_agent.data.transforms",
    "get_train_val_sliced": "jepa_agent.data.traj_dataset",
    "random_split_traj": "jepa_agent.data.traj_dataset",
    "split_traj_datasets": "jepa_agent.data.traj_dataset",
}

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


def __getattr__(name: str) -> Any:
    try:
        module = _PUBLIC[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_PUBLIC))
