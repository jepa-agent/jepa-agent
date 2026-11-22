"""Meta-World collections: the shared collection loader at the stored widths.

Layout and loader: :mod:`jepa_agent.data.collection`; the collector is
:mod:`jepa_agent.data.envs.metaworld_collect`. The state layout is the env's
(``obs(39) | native_success(1) | mocap(3) | qpos | qvel | rand_vec``, ranges in
the sidecar's ``source_manifest``); its width is fixed within a task's
collection, so the stored widths are the real ones. Actions are OUTGOING;
proprio is the real hand state. Actions/proprios are normalized (stats over
unpadded frames); states stay raw (the planner compares raw states).
"""

from collections.abc import Callable
from typing import Any

from jepa_agent.data.collection import load_collection_slice_train_val
from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.envs.metaworld.state import OBS_DIM


def load_metaworld_slice_train_val(
    transform: Callable | None, env_name: str, data_path: str, **kwargs: Any
) -> tuple[dict[str, TrajSlicerDataset], dict[str, TrajDataset]]:
    """See :func:`jepa_agent.data.collection.load_collection_slice_train_val`."""
    slices, trajs = load_collection_slice_train_val(None, transform, env_name, data_path, **kwargs)
    state_dim = trajs["train"].states.shape[-1]  # type: ignore[attr-defined]
    if state_dim < OBS_DIM + 1:
        raise ValueError(f"{env_name}: state_dim {state_dim} < obs+success ({OBS_DIM + 1})")
    return slices, trajs
