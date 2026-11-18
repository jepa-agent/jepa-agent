"""Isaac Lab 3.0 environments with kit-less Newton physics.

Shared scene/configuration/arm code lives here; each task has its own subpackage.
Simulator modules load lazily through task wrappers. Requires Python 3.12 and the
``envs-isaaclab`` extra for simulation; pure state utilities need neither.
"""

import sys
from importlib.util import find_spec


def require_isaaclab() -> None:
    """Check simulation prerequisites without loading the simulator."""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            "Isaac Lab 3.0 simulation requires Python 3.12; "
            f"running {sys.version_info[0]}.{sys.version_info[1]}. "
            "Use `uv sync --python 3.12 --extra envs-isaaclab`."
        )
    if find_spec("isaaclab") is None:
        raise ImportError(
            "Isaac Lab is missing; install the envs-isaaclab extra with "
            "`uv sync --python 3.12 --extra envs-isaaclab`."
        )
