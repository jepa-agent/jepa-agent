"""LeRobot rope collections, using the same state/action widths as the registered env."""

from collections.abc import Callable
from typing import Any

from jepa_agent.data.collection import load_collection_slice_train_val
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.envs.isaaclab.rope.state import ROPE_SPEC


def load_isaaclab_rope_slice_train_val(
    transform: Callable | None, data_path: str, **kwargs: Any
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """Load train/val with the registered task's widths and shared normalization."""
    return load_collection_slice_train_val(
        ROPE_SPEC, transform, "isaaclab_rope", data_path, **kwargs
    )
