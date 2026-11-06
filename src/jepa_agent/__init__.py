"""JEPA world models, planners, and environments for embodied agents.

The public surface is a few names re-exported here and resolved on first
use, so ``import jepa_agent`` needs neither torch nor gymnasium nor any
simulator: ``make`` and ``GymEnv`` (the gym view of an env), ``AgentEnv``,
``Task`` and ``EvalResult`` (the env contract) and ``register_env``. Each
import error surfaces at the first use of the name, naming the extra to
install.
"""

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0.dev0"

if TYPE_CHECKING:  # what the lazy names below resolve to, for type checkers and IDEs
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
    globals()[name] = value  # resolved once; later lookups skip this hook
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_PUBLIC))
