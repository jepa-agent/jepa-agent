"""Environment registry: name -> AgentEnv factory, plus gymnasium registration.

``make_env`` is the single entry point for constructing an evaluation env from a
name and a :class:`~jepa_agent.envs.shifts.ShiftSpec`. Third-party suites
(ogbench, metaworld, libero, ...) plug in later as thin adapter wrappers with
their own factory entries — never vendored code.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import gymnasium

from jepa_agent.envs.core import AgentEnv
from jepa_agent.envs.corruption import CorruptionWrapper
from jepa_agent.envs.shifts import ShiftSpec, VisualShift

_FACTORIES: dict[str, Callable[..., AgentEnv]] = {}


def register_env(name: str, factory: Callable[..., AgentEnv]) -> None:
    if name in _FACTORIES:
        raise ValueError(f"Env '{name}' is already registered")
    _FACTORIES[name] = factory


def make_env(name: str, shift: ShiftSpec | None = None, **kwargs: Any) -> AgentEnv:
    """Build the named env under a shift; installs sensor-level wrappers.

    Visual corruption is universal (any env with a ``"visual"`` obs key), so it
    is stripped here and applied as a :class:`CorruptionWrapper` — an env's
    "visual" axis support refers to renderer changes (colors), not corruption.
    """
    if name not in _FACTORIES:
        raise ValueError(f"Unknown env '{name}'. Registered: {sorted(_FACTORIES)}")
    corruption = None
    if shift is not None and shift.visual is not None and shift.visual.corruption:
        corruption = shift.visual.corruption
        stripped = dataclasses.replace(shift.visual, corruption=None)
        # Drop the visual axis entirely when corruption was its only field, so
        # envs without renderer-color support still accept the shift.
        visual: VisualShift | None = stripped
        if stripped == VisualShift():
            visual = None
        shift = dataclasses.replace(shift, visual=visual)
    env = _FACTORIES[name](shift=shift, **kwargs)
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


def _point_maze_factory(maze: str = "u_maze", **kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    return PointMazeAgentEnv(maze=maze, **kwargs)


def _point_maze_medium_factory(maze: str = "medium", **kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    return PointMazeAgentEnv(maze=maze, **kwargs)


def _dmc_reacher_hard_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.dmc.reacher import DMCReacherAgentEnv

    return DMCReacherAgentEnv(**kwargs)


def _dmc_cartpole_swingup_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.dmc.cartpole import DMCCartpoleAgentEnv

    return DMCCartpoleAgentEnv(**kwargs)


def _dmc_ball_in_cup_catch_factory(**kwargs: Any) -> AgentEnv:
    from jepa_agent.envs.dmc.ball_in_cup import DMCBallInCupAgentEnv

    return DMCBallInCupAgentEnv(**kwargs)


# PushT and PushObj share the environment class; PushObj differs only in the
# dataset/goal segments (and shape shifts) driven from configs.
register_env("pusht", _pusht_factory)
register_env("pushobj", _pusht_factory)
# TwoRoom and the point mazes have no gymnasium surface: SyncVectorAgentEnv only.
register_env("tworoom", _tworoom_factory)
register_env("point_maze", _point_maze_factory)
register_env("point_maze_medium", _point_maze_medium_factory)
# DM Control does not expose a gymnasium surface; keep it in process initially
# (its MuJoCo rendering contexts are not fork-safe).
register_env("dmc_reacher_hard", _dmc_reacher_hard_factory)
register_env("dmc_cartpole_swingup", _dmc_cartpole_swingup_factory)
register_env("dmc_ball_in_cup_catch", _dmc_ball_in_cup_catch_factory)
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
