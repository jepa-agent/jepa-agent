"""Environment registry: name -> AgentEnv factory, plus gymnasium registration.

``make_env`` is the single entry point for constructing an evaluation env from a
name and the env's constructor kwargs. Third-party suites (ManiSkill, OGBench;
metaworld, libero, ... to come) plug in as thin adapter wrappers with their own
factory entries; a variant the upstream suite does not ship is a subclass of its
env (``maniskill/tasks.py``, ``ogbench/tasks.py``), never a copy of the suite.
"""

from collections.abc import Callable
from typing import Any

try:
    import gymnasium
except ImportError:  # every env extra installs it; make_env itself needs none of it
    gymnasium = None  # type: ignore[assignment]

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


def _metaworld_factory(task: str) -> Callable[..., AgentEnv]:
    def factory(**kwargs: Any) -> AgentEnv:
        from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv

        return MetaworldAgentEnv(task=task, **kwargs)

    return factory


def _ogbench_factory(task: str) -> Callable[..., AgentEnv]:
    def factory(**kwargs: Any) -> AgentEnv:
        from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

        return OGBenchAgentEnv(task=task, **kwargs)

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
# dataset/goal segments (and block shapes) driven from configs.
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
# OGBench tasks (point-maze locomaze + cube manipspace; MuJoCo rendering):
# SyncVectorAgentEnv only.
for _og_name in (
    "ogbench_point_arena",
    "ogbench_point_maze",
    "ogbench_point_bottleneck",
    "ogbench_point_circle",
    "ogbench_point_spiral",
    "ogbench_cube_single",
):
    register_env(_og_name, _ogbench_factory(_og_name))

# Meta-World MT50 tasks (MuJoCo + EGL rendering): SyncVectorAgentEnv only. One factory per
# task, name baked in (env config carries no task kwarg). state.py is sim-free to import.
from jepa_agent.envs.metaworld.state import MT50_TASKS as _MW_TASKS  # noqa: E402
from jepa_agent.envs.metaworld.state import slug as _mw_slug  # noqa: E402

for _mw_task in _MW_TASKS:
    _mw_reg = _mw_slug(_mw_task)  # e.g. metaworld_drawer_open -- the TASKS key the wrapper expects
    register_env(_mw_reg, _metaworld_factory(_mw_reg))

# Gymnasium ids, registered when gymnasium is installed. The v1 ids are the
# goal-reaching episode env over the AgentEnv (jepa_agent.envs.gym_env.GymEnv,
# the same object `jepa_agent.make` returns); `gymnasium.make(id, **kwargs)`
# forwards kwargs to `make`, so `tasks=` and `max_env_steps=` work there too.
# The v0 ids expose the raw PushT sim and are deprecated: they stay registered
# so existing callers keep working, and go away in a later release.
if gymnasium is not None:
    for _gym_id, _env_name in (
        ("jepa_agent/PushT-v1", "pusht"),
        ("jepa_agent/PushObj-v1", "pushobj"),
    ):
        gymnasium.register(
            id=_gym_id, entry_point="jepa_agent.envs.gym_env:make", kwargs={"name": _env_name}
        )
    for _gym_id in ("jepa_agent/PushT-v0", "jepa_agent/PushObj-v0"):
        gymnasium.register(
            id=_gym_id,
            entry_point="jepa_agent.envs.pusht.env:PushTEnv",
            disable_env_checker=True,
        )
