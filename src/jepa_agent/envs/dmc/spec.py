"""Pinned identities and science constants for supported DM Control tasks."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DMCTaskSpec:
    """Static contract shared by an environment, collector, and dataset."""

    env_name: str
    domain: str
    task: str
    state_dim: int
    action_dim: int
    qpos_dim: int
    criterion: str
    thresholds: tuple[tuple[str, float], ...]
    native_target_visible: bool = False

    @property
    def state_layout(self) -> dict[str, list[int]]:
        return {"qpos": [0, self.qpos_dim], "qvel": [self.qpos_dim, self.state_dim]}

    @property
    def goal_contract(self) -> dict[str, Any]:
        return {
            "type": "visual_state",
            "criterion": self.criterion,
            **dict(self.thresholds),
            "velocities_affect_success": False,
        }


JOINT_SUCCESS_DIST = 0.2
FINGERTIP_SUCCESS_DIST = 0.05
LINK_LENGTHS = np.array([0.12, 0.12], dtype=np.float64)

CART_SUCCESS_DIST = 0.1
POLE_ANGLE_SUCCESS_DIST = 0.1

CUP_SUCCESS_DIST = 0.05
BALL_SUCCESS_DIST = 0.05

REACHER_HARD = DMCTaskSpec(
    env_name="dmc_reacher_hard",
    domain="reacher",
    task="hard",
    state_dim=4,
    action_dim=2,
    qpos_dim=2,
    criterion="wrapped_joint_and_fingertip",
    thresholds=(
        ("joint_distance_lt", JOINT_SUCCESS_DIST),
        ("fingertip_distance_lt", FINGERTIP_SUCCESS_DIST),
    ),
)

CARTPOLE_SWINGUP = DMCTaskSpec(
    env_name="dmc_cartpole_swingup",
    domain="cartpole",
    task="swingup",
    state_dim=4,
    action_dim=1,
    qpos_dim=2,
    criterion="cart_and_wrapped_pole",
    thresholds=(
        ("cart_distance_lt", CART_SUCCESS_DIST),
        ("pole_angle_distance_lt", POLE_ANGLE_SUCCESS_DIST),
    ),
)

BALL_IN_CUP_CATCH = DMCTaskSpec(
    env_name="dmc_ball_in_cup_catch",
    domain="ball_in_cup",
    task="catch",
    state_dim=8,
    action_dim=2,
    qpos_dim=4,
    criterion="cup_and_ball_position",
    thresholds=(
        ("cup_distance_lt", CUP_SUCCESS_DIST),
        ("ball_distance_lt", BALL_SUCCESS_DIST),
    ),
    native_target_visible=True,
)

TASK_SPECS = MappingProxyType(
    {spec.env_name: spec for spec in (REACHER_HARD, CARTPOLE_SWINGUP, BALL_IN_CUP_CATCH)}
)


def get_task_spec(env_name: str) -> DMCTaskSpec:
    try:
        return TASK_SPECS[env_name]
    except KeyError as error:
        raise ValueError(
            f"Unknown DM Control environment {env_name!r}; choose from {sorted(TASK_SPECS)}"
        ) from error


# Backwards-compatible reacher aliases. New code should use REACHER_HARD.
ENV_NAME = REACHER_HARD.env_name
DOMAIN = REACHER_HARD.domain
TASK = REACHER_HARD.task
STATE_DIM = REACHER_HARD.state_dim
ACTION_DIM = REACHER_HARD.action_dim
