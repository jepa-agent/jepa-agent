"""Environments for embodied-agent evaluation.

The interface contract lives in :mod:`jepa_agent.envs.core` and needs only numpy.
Concrete envs require the matching extra (``jepa-agent[envs-pusht]``) and are
built via :func:`jepa_agent.envs.registration.make_env`, which is not re-exported
here so this package imports cleanly without simulator dependencies.
"""

from jepa_agent.envs.core import (
    AgentEnv,
    BaseEnvWrapper,
    EvalResult,
    Feedback,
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
    "Feedback",
    "LayoutShift",
    "ObsDict",
    "ShapeShift",
    "ShiftSpec",
    "VisualShift",
    "stack_obs_dicts",
]
