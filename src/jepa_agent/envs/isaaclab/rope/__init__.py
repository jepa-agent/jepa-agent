"""Rope manipulation on the Newton physics engine, pushed by a Franka FR3.

Requires the ``envs-isaaclab`` extra and a CUDA device. Only the pure pieces are
re-exported here (state layout, metric, action sampling); the simulator lives in
:mod:`jepa_agent.envs.isaaclab.rope.scene` and is imported lazily by the wrapper, so this
package imports cleanly without Newton installed.
"""

from jepa_agent.envs.isaaclab.config import WORKSPACE_X, WORKSPACE_Y
from jepa_agent.envs.isaaclab.rope.config import (
    PUSH_OVERSHOOT,
    START_CLEARANCE,
    RopeSceneConfig,
)
from jepa_agent.envs.isaaclab.rope.state import (
    SUCCESS_CHAMFER_M,
    chamfer_distance,
    pack,
    positions,
    sample_push_action,
    transform_state,
    unpack,
)

__all__ = [
    "PUSH_OVERSHOOT",
    "START_CLEARANCE",
    "SUCCESS_CHAMFER_M",
    "WORKSPACE_X",
    "WORKSPACE_Y",
    "RopeSceneConfig",
    "chamfer_distance",
    "pack",
    "positions",
    "sample_push_action",
    "transform_state",
    "unpack",
]
