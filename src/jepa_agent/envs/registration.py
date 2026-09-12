"""Environment registry: name -> AgentEnv factory, plus gymnasium registration.

``make_env`` is the single entry point for constructing an evaluation env from a
name and the env's constructor kwargs. Third-party suites
(ogbench, metaworld, libero, ...) plug in later as thin adapter wrappers with
their own factory entries — never vendored code.
"""

import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import gymnasium

from jepa_agent.envs.core import AgentEnv
from jepa_agent.envs.corruption import CorruptionWrapper


@dataclass(frozen=True)
class _Registration:
    factory: Callable[..., AgentEnv] | str
    defaults: dict[str, Any] = field(default_factory=dict)
    supports_async: bool = True

    def load_factory(self) -> Callable[..., AgentEnv]:
        if isinstance(self.factory, str):
            module, name = self.factory.split(":")
            return getattr(importlib.import_module(module), name)
        return self.factory


_FACTORIES: dict[str, _Registration] = {}


def register_env(
    name: str,
    factory: Callable[..., AgentEnv] | str,
    *,
    defaults: Mapping[str, Any] | None = None,
    supports_async: bool = True,
) -> None:
    """Register a callable or a lazy ``module:class`` with constructor defaults."""
    if name in _FACTORIES:
        raise ValueError(f"Env '{name}' is already registered")
    _FACTORIES[name] = _Registration(factory, dict(defaults or {}), supports_async)


def _registration(name: str) -> _Registration:
    if name not in _FACTORIES:
        raise ValueError(f"Unknown env '{name}'. Registered: {sorted(_FACTORIES)}")
    return _FACTORIES[name]


def resolve_env_kwargs(name: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Fill defaults from the constructor signature; never instantiate a simulator."""
    entry = _registration(name)
    signature = inspect.signature(entry.load_factory())
    bound = signature.bind(**(entry.defaults | dict(kwargs)))
    bound.apply_defaults()
    resolved = dict(bound.arguments)
    for key, parameter in signature.parameters.items():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            resolved.update(resolved.pop(key))
        elif parameter.kind == inspect.Parameter.VAR_POSITIONAL and resolved.pop(key):
            raise TypeError("Environment configs require keyword arguments")
    return resolved


def supports_async(name: str) -> bool:
    return _registration(name).supports_async


def make_env(
    name: str,
    corruption: str | None = None,
    *,
    corruption_level: float | None = None,
    corruption_seed: int | None = None,
    **kwargs: Any,
) -> AgentEnv:
    """Build the named env from its constructor ``kwargs``; installs sensor-level
    wrappers.

    Visual corruption is universal (any env with a ``"visual"`` obs key), so it
    is not an env parameter: it is applied as a :class:`CorruptionWrapper`
    around whatever env was built.
    """
    entry = _registration(name)
    env = entry.load_factory()(**(entry.defaults | kwargs))
    if corruption is not None:
        env = CorruptionWrapper(
            env, corruption=corruption, level=corruption_level, seed=corruption_seed
        )
    return env


# PushT and PushObj share the environment class; PushObj differs only in the
# dataset/goal segments (and block shapes) driven from configs.
register_env("pusht", "jepa_agent.envs.pusht.wrapper:PushTAgentEnv")
register_env("pushobj", "jepa_agent.envs.pusht.wrapper:PushTAgentEnv")
# TwoRoom and the point mazes have no gymnasium surface: SyncVectorAgentEnv only.
register_env("tworoom", "jepa_agent.envs.tworoom.wrapper:TwoRoomAgentEnv", supports_async=False)
register_env(
    "point_maze", "jepa_agent.envs.pointmaze.wrapper:PointMazeAgentEnv", supports_async=False
)
register_env(
    "point_maze_medium",
    "jepa_agent.envs.pointmaze.wrapper:PointMazeAgentEnv",
    defaults={"maze": "medium"},
    supports_async=False,
)
# ManiSkill3 tabletop tasks (SAPIEN/Vulkan rendering): SyncVectorAgentEnv only.
for _ms_name in (
    "maniskill_pickcube",
    "maniskill_pokecube",
    "maniskill_pushcube",
    "maniskill_pickbanana",
    "maniskill_pullcube",
    "maniskill_pullcubetool",
    "maniskill_reach",
    "maniskill_stackcube",
):
    register_env(
        _ms_name,
        "jepa_agent.envs.maniskill.wrapper:ManiSkillAgentEnv",
        defaults={"task": _ms_name},
        supports_async=False,
    )

# The gymnasium ids expose the raw sim (the AgentEnv wrapper composes it and
# is not itself a gymnasium.Env).
for _gym_id in ("jepa_agent/PushT-v0", "jepa_agent/PushObj-v0"):
    gymnasium.register(
        id=_gym_id,
        entry_point="jepa_agent.envs.pusht.env:PushTEnv",
        disable_env_checker=True,
    )
