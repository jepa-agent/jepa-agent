"""ManiSkill (mmbench2) collections: the shared loader bound to the ManiSkill task table.

Layout and loader: :mod:`jepa_agent.data.collection` (one LeRobot v3.0 dataset per
split). ManiSkill specifics: states
and actions are zero-padded on disk (128 / 16 wide) and sliced to the widths in
:data:`jepa_agent.envs.maniskill.state.TASKS`; proprio is the zeros(1)
placeholder (mmbench2 carries none; models ablate it via ``proprio_encoder: none``).
"""

from collections.abc import Callable
from typing import Any

from jepa_agent.data.collection import CollectionDataset, load_collection_slice_train_val
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.envs.maniskill.state import TASKS


class ManiSkillDataset(CollectionDataset):
    def __init__(self, env_name: str, data_path: Any, **kwargs: Any) -> None:
        super().__init__(TASKS[env_name], env_name, data_path, **kwargs)


def load_maniskill_slice_train_val(
    transform: Callable | None, env_name: str, data_path: str, **kwargs: Any
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """See :func:`jepa_agent.data.collection.load_collection_slice_train_val`."""
    return load_collection_slice_train_val(
        TASKS[env_name], transform, env_name, data_path, **kwargs
    )
