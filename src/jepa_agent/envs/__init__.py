"""Environments for embodied-agent evaluation.

The interface contract lives in :mod:`jepa_agent.envs.core`; concrete env families
(PushT, mazes, ...) arrive per docs/roadmap.md phase 1.
"""

from jepa_agent.envs.core import (
    AgentEnv,
    BaseEnvWrapper,
    EvalResult,
    ObsDict,
    stack_obs_dicts,
)
from jepa_agent.envs.shifts import (
    DynamicsShift,
    LayoutShift,
    ShapeShift,
    ShiftSpec,
    VisualShift,
)

__all__ = [
    "AgentEnv",
    "BaseEnvWrapper",
    "DynamicsShift",
    "EvalResult",
    "LayoutShift",
    "ObsDict",
    "ShapeShift",
    "ShiftSpec",
    "VisualShift",
    "stack_obs_dicts",
]
