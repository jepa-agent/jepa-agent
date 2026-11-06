"""JEPA world models, planners, and environments for embodied agents.

The public names below resolve on first use, so ``import jepa_agent`` needs
neither torch, gymnasium nor a simulator.
"""

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0.dev0"

if TYPE_CHECKING:
    from jepa_agent.envs.core import AgentEnv as AgentEnv
    from jepa_agent.envs.core import EvalResult as EvalResult
    from jepa_agent.envs.core import Task as Task
    from jepa_agent.envs.gym_env import GymEnv as GymEnv
    from jepa_agent.envs.gym_env import make as make
    from jepa_agent.envs.registration import register_env as register_env

#: public name -> (module, attribute)
_PUBLIC = {
    "AgentEnv": ("jepa_agent.envs.core", "AgentEnv"),
    "EvalResult": ("jepa_agent.envs.core", "EvalResult"),
    "Task": ("jepa_agent.envs.core", "Task"),
    "GymEnv": ("jepa_agent.envs.gym_env", "GymEnv"),
    "make": ("jepa_agent.envs.gym_env", "make"),
    "register_env": ("jepa_agent.envs.registration", "register_env"),
}

__all__ = ["__version__", *sorted(_PUBLIC)]


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _PUBLIC[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_PUBLIC))
