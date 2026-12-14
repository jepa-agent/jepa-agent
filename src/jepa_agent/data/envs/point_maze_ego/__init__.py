"""Egocentric PointMaze data: loading, packing and collecting driving trajectories.

- :mod:`.loader`: the loader, and ``pack``, which converts a train/val pair of raw
  collections into one LeRobot v3.0 root (``python -m jepa_agent.data.envs.point_maze_ego
  pack``, through ``__main__``).
- :mod:`.collect`: collect one driving trajectory in the raw tensor layout.

The loader's names resolve on first use, so the collector starts without the ``train``
extra that the loader needs.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jepa_agent.data.envs.point_maze_ego.loader import (
        PointMazeEgoDataset,
        load_point_maze_ego_planning,
        load_point_maze_ego_train_val,
    )

__all__ = ["PointMazeEgoDataset", "load_point_maze_ego_planning", "load_point_maze_ego_train_val"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from jepa_agent.data.envs.point_maze_ego import loader

    value = getattr(loader, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
