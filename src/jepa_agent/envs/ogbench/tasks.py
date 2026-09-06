"""Register the OGBench point-maze ids the mmbench2 collections use.

Importing this module registers the maze variants that OGBench does not register
itself, mirroring mmbench2's ``src/envs/ogbench.py``: ``arena`` from OGBench's own
``locomaze.maze`` factory, and ``bottleneck``/``circle``/``spiral`` from the
vendored :mod:`jepa_agent.envs.ogbench.maze_tasks`. ``pointmaze-medium-v0`` comes
from OGBench directly (registered by importing ``ogbench.locomaze``). All use the
400-step episode budget of the collections. Imported lazily by the wrapper because
it pulls in MuJoCo.
"""

import ogbench.locomaze  # noqa: F401  (registers pointmaze-medium-v0 and friends)
from gymnasium.envs.registration import register, registry

_MAX_EPISODE_STEPS = 400

#: env id -> (entry point module:factory, maze_type). ``arena`` uses OGBench's
#: own factory; the custom mazes use the vendored one.
_POINT_MAZES = {
    "pointmaze-arena-v0": ("ogbench.locomaze.maze:make_maze_env", "arena"),
    "pointmaze-bottleneck-v0": ("jepa_agent.envs.ogbench.maze_tasks:make_maze_env", "bottleneck"),
    "pointmaze-circle-v0": ("jepa_agent.envs.ogbench.maze_tasks:make_maze_env", "circle"),
    "pointmaze-spiral-v0": ("jepa_agent.envs.ogbench.maze_tasks:make_maze_env", "spiral"),
}


def register_point_mazes() -> None:
    for env_id, (entry_point, maze_type) in _POINT_MAZES.items():
        if env_id in registry:
            continue
        register(
            id=env_id,
            entry_point=entry_point,
            max_episode_steps=_MAX_EPISODE_STEPS,
            kwargs=dict(loco_env_type="point", maze_env_type="maze", maze_type=maze_type),
        )


register_point_mazes()
