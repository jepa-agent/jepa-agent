"""OGBench collections: the shared loader bound to the OGBench task table.

Layout and loader: :mod:`jepa_agent.data.collection` (one LeRobot v3.0 dataset per
split). The point mazes come from
mmbench2 (padded 128 / 16 widths, zeros(1) proprio); the cube collection from LeWM's
``cube_single_expert`` file at its real widths with the arm's 19-dim proprio. Both
are sliced to the widths in :data:`jepa_agent.envs.ogbench.state.TASKS`.
"""

from collections.abc import Callable
from typing import Any

from jepa_agent.data.collection import CollectionDataset, load_collection_slice_train_val
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.envs.ogbench.state import TASKS


class OGBenchDataset(CollectionDataset):
    def __init__(self, env_name: str, data_path: Any, **kwargs: Any) -> None:
        super().__init__(TASKS[env_name], env_name, data_path, **kwargs)


def load_ogbench_slice_train_val(
    transform: Callable | None, env_name: str, data_path: str, **kwargs: Any
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """See :func:`jepa_agent.data.collection.load_collection_slice_train_val`."""
    return load_collection_slice_train_val(
        TASKS[env_name], transform, env_name, data_path, **kwargs
    )
