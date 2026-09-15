"""Environment registry: name -> AgentEnv factory, plus gymnasium registration.

``make_env`` is the single entry point for constructing an evaluation env from a
name and the env's constructor kwargs. Third-party suites
(ogbench, metaworld, libero, ...) plug in later as thin adapter wrappers with
their own factory entries — never vendored code.
"""

from collections.abc import Callable
from typing import Any

import gymnasium

from jepa_agent.envs.core import AgentEnv
from jepa_agent.envs.corruption import CorruptionWrapper

_FACTORIES: dict[str, Callable[..., AgentEnv]] = {}


def register_env(name: str, factory: Callable[..., AgentEnv]) -> None:
    if name in _FACTORIES:
        raise ValueError(f"Env '{name}' is already registered")
    _FACTORIES[name] = factory


def make_env(name: str, corruption: str | None = None, **kwargs: Any) -> AgentEnv:
    """Build the named env from its constructor ``kwargs``; installs sensor-level
    wrappers.

    Visual corruption is universal (any env with a ``"visual"`` obs key), so it
    is not an env parameter: it is applied as a :class:`CorruptionWrapper`
    around whatever env was built.
    """
    if name not in _FACTORIES:
        raise ValueError(f"Unknown env '{name}'. Registered: {sorted(_FACTORIES)}")
    env = _FACTORIES[name](**kwargs)
    if corruption is not None:
        env = CorruptionWrapper(env, corruption=corruption)
    return env


def _pusht_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.pusht.wrapper import PushTAgentEnv

    return PushTAgentEnv(**kwargs)


def _tworoom_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.tworoom.wrapper import TwoRoomAgentEnv

    return TwoRoomAgentEnv(**kwargs)


def _maniskill_factory(task: str) -> Callable[..., AgentEnv]:
    def factory(**kwargs: Any) -> AgentEnv:
        from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

        return ManiSkillAgentEnv(task=task, **kwargs)

    return factory


def _newton_rope_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.newton.rope.wrapper import RopeAgentEnv

    return RopeAgentEnv(**kwargs)


def _point_maze_factory(maze: str = "u_maze", **kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    return PointMazeAgentEnv(maze=maze, **kwargs)


def _point_maze_medium_factory(maze: str = "medium", **kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    return PointMazeAgentEnv(maze=maze, **kwargs)


# PushT and PushObj share the environment class; PushObj differs only in the
# dataset/goal segments (and block shapes) driven from configs.
register_env("pusht", _pusht_factory)
register_env("pushobj", _pusht_factory)
# TwoRoom and the point mazes have no gymnasium surface: SyncVectorAgentEnv only.
register_env("tworoom", _tworoom_factory)
register_env("point_maze", _point_maze_factory)
register_env("point_maze_medium", _point_maze_medium_factory)
# Newton tasks (Warp/CUDA): SyncVectorAgentEnv only, GPU nodes only. Named for
# the engine, as the ManiSkill tasks are, so the granular arm-control version of
# this task can sit beside it rather than rename it.
register_env("newton_rope", _newton_rope_factory)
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
    register_env(_ms_name, _maniskill_factory(_ms_name))

# The gymnasium ids expose the raw sim (the AgentEnv wrapper composes it and
# is not itself a gymnasium.Env).
for _gym_id in ("jepa_agent/PushT-v0", "jepa_agent/PushObj-v0"):
    gymnasium.register(
        id=_gym_id,
        entry_point="jepa_agent.envs.pusht.env:PushTEnv",
        disable_env_checker=True,
    )
