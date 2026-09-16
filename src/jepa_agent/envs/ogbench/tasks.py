"""The OGBench point-maze ids the mmbench2 collections use, including mmbench2's own mazes.

OGBench registers ``pointmaze-medium-v0``. The collections also use ``arena``
(an OGBench maze map with no registered point-maze id) and three mazes mmbench2
added — ``bottleneck``, ``circle``, ``spiral`` (``src/envs/tasks/ogbench_maze.py``,
Copyright (c) 2026 Nicklas Hansen, MIT). Those three are OGBench's ``MazeEnv`` with
a different map and task set, so they are a subclass over the two tables below
rather than a copy of the class: OGBench defines the class inside
``make_maze_env`` and picks the map with ``if``/``elif`` in ``__init__``, so the
subclass re-does that one step and inherits everything else (MJCF walls, reset,
step, success, rendering). Importing this module registers the ids; the wrapper
imports it lazily because it pulls in MuJoCo.
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Any

import mujoco
import numpy as np
import ogbench.locomaze  # noqa: F401  (registers pointmaze-medium-v0 and friends)
from gymnasium.envs.registration import register, registry
from gymnasium.spaces import Box
from ogbench.locomaze import maze as og_maze

#: mmbench2's extra maze maps, ``#`` wall / ``.`` free, row 0 at the top as OGBench
#: lays them out. Transcribed from mmbench2's 0/1 grids (checked equal at migration);
#: the geometry must match the collections the models train on.
MAZE_MAPS: dict[str, tuple[str, ...]] = {
    "bottleneck": (
        "########",
        "#..##..#",
        "#..##..#",
        "#......#",
        "#......#",
        "#..##..#",
        "#..##..#",
        "########",
    ),
    "circle": (
        "########",
        "##....##",
        "#..##..#",
        "#.####.#",
        "#.####.#",
        "#..##..#",
        "##....##",
        "########",
    ),
    "spiral": (
        "########",
        "#......#",
        "#.#.##.#",
        "#.#....#",
        "#....#.#",
        "#.##.#.#",
        "#......#",
        "########",
    ),
}
#: (i, j) cells a task may start or end in; a task is every ordered pair at
#: least MIN_TASK_DISTANCE cells apart, in this order (task ids follow it).
TASK_CELLS: dict[str, tuple[tuple[int, int], ...]] = {
    "bottleneck": (
        *[(1, 1), (1, 2), (2, 1), (2, 2)],
        *[(5, 5), (5, 6), (6, 5), (6, 6)],
        *[(1, 5), (2, 5), (1, 6), (2, 6)],
        *[(5, 1), (6, 1), (5, 2), (6, 2)],
        *[(3, 3), (3, 4), (4, 3), (4, 4)],
    ),
    "circle": (
        *[(2, 1), (1, 2), (2, 2), (3, 1), (1, 3)],
        *[(4, 1), (5, 1), (5, 2), (6, 2), (6, 3)],
        *[(6, 4), (6, 5), (5, 5), (5, 6), (4, 6)],
        *[(1, 4), (1, 5), (2, 5), (2, 6), (3, 6)],
    ),
    "spiral": (
        *[(1, 1), (1, 2), (2, 1)],
        *[(1, 6), (2, 6), (1, 5)],
        *[(6, 1), (6, 2), (5, 1)],
        *[(6, 6), (5, 6), (6, 5)],
        *[(3, 3), (3, 4), (4, 3), (4, 4)],
    ),
}
MIN_TASK_DISTANCE = 3  # manhattan cells between a task's start and goal
#: the collections' episode budget. The wrapper passes its own ``max_episode_steps``
#: to ``gymnasium.make``, which overrides this for evaluation.
MAX_EPISODE_STEPS = 400


def parse_map(rows: tuple[str, ...]) -> np.ndarray:
    grid = np.array([[1 if c == "#" else 0 for c in row] for row in rows])
    if grid.ndim != 2 or any(set(row) - {"#", "."} for row in rows):
        raise ValueError("a maze map is equal-length rows of '#' and '.'")
    return grid


_BASE_CLASSES: dict[str, type] = {}


def _ogbench_maze_class(loco_env_type: str) -> type:
    """OGBench builds ``MazeEnv`` inside ``make_maze_env``; instantiate one arena
    maze to get the class (cached per locomotion type — its methods close over it)."""
    if loco_env_type not in _BASE_CLASSES:
        probe = og_maze.make_maze_env(loco_env_type, "maze", maze_type="arena")
        _BASE_CLASSES[loco_env_type] = type(probe)
        probe.close()
    return _BASE_CLASSES[loco_env_type]


def _custom_maze_class(loco_env_type: str) -> type:
    base = _ogbench_maze_class(loco_env_type)
    loco_env_class = base.__mro__[1]  # PointEnv / AntEnv / HumanoidEnv

    class CustomMazeEnv(base):  # type: ignore[misc, valid-type]
        """OGBench's MazeEnv with the map from MAZE_MAPS and the tasks from TASK_CELLS."""

        def __init__(
            self,
            maze_type: str,
            maze_unit: float = 4.0,
            maze_height: float = 0.5,
            terminate_at_goal: bool = True,
            success_timing: str = "post",
            ob_type: str = "states",
            add_noise_to_goal: bool = True,
            reward_task_id: int | None = None,
            use_oracle_rep: bool = False,
            **kwargs: Any,
        ) -> None:
            # Mirrors OGBench 1.2's MazeEnv.__init__ up to the map selection; the
            # 'pixels' observation mode (a recoloured floor texture) is not needed here.
            if ob_type != "states":
                raise ValueError(
                    f"{maze_type}: only ob_type='states' is supported, got {ob_type!r}"
                )
            if success_timing not in ("pre", "post"):
                raise ValueError(f"success_timing must be 'pre' or 'post', got {success_timing!r}")
            self._maze_type = maze_type
            self._maze_unit = maze_unit
            self._maze_height = maze_height
            self._terminate_at_goal = terminate_at_goal
            self._success_timing = success_timing
            self._ob_type = ob_type
            self._add_noise_to_goal = add_noise_to_goal
            self._reward_task_id = reward_task_id
            self._use_oracle_rep = use_oracle_rep
            self._offset_x = 4
            self._offset_y = 4
            self._noise = 1
            self._goal_tol = 1.0 if loco_env_type == "point" else 0.5
            self._teleport_info = None
            self.maze_map = parse_map(MAZE_MAPS[maze_type])

            tree = ET.parse(self.xml_file)
            self.update_tree(tree)
            # MuJoCo compiles the model from the file at construction; the file is
            # not needed afterwards, so it does not outlive this call.
            fd, maze_xml_file = tempfile.mkstemp(text=True, suffix=".xml")
            os.close(fd)
            try:
                tree.write(maze_xml_file)
                # The locomotion env's __init__, as OGBench's own __init__ calls it;
                # the class is only known at runtime, hence the ignore.
                loco_env_class.__init__(self, xml_file=maze_xml_file, **kwargs)  # type: ignore[misc]
            finally:
                os.unlink(maze_xml_file)

            if self.camera_id is None and self.camera_name is None:
                camera = mujoco.MjvCamera()
                camera.lookat[0] = 2 * (self.maze_map.shape[1] - 3)
                camera.lookat[1] = 2 * (self.maze_map.shape[0] - 3)
                camera.distance = 5 * (self.maze_map.shape[1] - 2)
                camera.elevation = -90
                self.custom_camera = camera
            else:
                self.custom_camera = self.camera_id or self.camera_name

            self.task_infos: list[dict[str, Any]] = []
            self.cur_task_id = None
            self.cur_task_info = None
            self.set_tasks()
            self.num_tasks = len(self.task_infos)
            self.cur_goal_xy = np.zeros(2)
            self.custom_renderer = None
            ex_ob = self.get_ob()
            self.observation_space = Box(
                low=-np.inf, high=np.inf, shape=ex_ob.shape, dtype=ex_ob.dtype
            )

        def set_tasks(self) -> None:
            cells = TASK_CELLS[self._maze_type]
            pairs = [
                (a, b)
                for a in cells
                for b in cells
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) >= MIN_TASK_DISTANCE
            ]
            self.task_infos = [
                dict(
                    task_name=f"task{i + 1}",
                    init_ij=a,
                    init_xy=self.ij_to_xy(a),
                    goal_ij=b,
                    goal_xy=self.ij_to_xy(b),
                )
                for i, (a, b) in enumerate(pairs)
            ]
            if self._reward_task_id == 0:
                self._reward_task_id = 1  # OGBench's default task

    return CustomMazeEnv


def make_maze_env(loco_env_type: str, maze_env_type: str, maze_type: str, **kwargs: Any) -> Any:
    """gymnasium entry point: mmbench2's mazes from the subclass, OGBench's from OGBench."""
    if maze_type not in MAZE_MAPS:
        return og_maze.make_maze_env(loco_env_type, maze_env_type, maze_type=maze_type, **kwargs)
    if maze_env_type != "maze":
        raise ValueError(f"{maze_type} exists only as a 'maze' env, got {maze_env_type!r}")
    return _custom_maze_class(loco_env_type)(maze_type=maze_type, **kwargs)


def register_point_mazes() -> None:
    """Register every point-maze id in :data:`~jepa_agent.envs.ogbench.state.TASKS`
    that OGBench does not register itself."""
    from jepa_agent.envs.ogbench.state import TASKS, PointMazeTask

    for task in TASKS.values():
        if isinstance(task, PointMazeTask) and task.env_id not in registry:
            register(
                id=task.env_id,
                entry_point="jepa_agent.envs.ogbench.tasks:make_maze_env",
                max_episode_steps=MAX_EPISODE_STEPS,
                kwargs=dict(loco_env_type="point", maze_env_type="maze", maze_type=task.maze_type),
            )


register_point_mazes()
