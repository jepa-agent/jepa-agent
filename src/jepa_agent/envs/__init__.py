"""Environments for embodied-agent evaluation.

The interface contract lives in :mod:`jepa_agent.envs.core`; concrete env families
(PushT, mazes, ...) arrive per docs/roadmap.md phase 1.
"""

from jepa_agent.envs.core import (
    AgentEnv,
    BaseEnvWrapper,
    DynamicsShift,
    EvalResult,
    LayoutShift,
    ObsDict,
    ShapeShift,
    ShiftSpec,
    VisualShift,
    stack_obs_dicts,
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
