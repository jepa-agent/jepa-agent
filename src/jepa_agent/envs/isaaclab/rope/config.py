"""Planar rope chain configuration, shared by scalar and batched wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from jepa_agent.envs.isaaclab.config import IsaacLabSceneConfig


@dataclass(frozen=True)
class RopeSceneConfig(IsaacLabSceneConfig):
    camera_eye: tuple[float, float, float] = (1.15, -0.85, 0.9)
    camera_target: tuple[float, float, float] = (0.42, 0.0, 0.18)
    camera_fov: float = 45.0
    rope_length: float = 0.26
    rope_segments: int = 12
    rope_radius: float = 0.008
    chain_density: float = 900.0
    chain_joint_friction: float = 0.02
    chain_bend_stiffness: float = 0.003
    chain_bend_damping: float = 0.001
    chain_bend_limit: float = 0.7
    chain_slide_friction: float = 0.4
    chain_slide_damping: float = 1.0
    chain_capsule_overlap: float = 0.5
    rope_center: tuple[float, float] = (0.5, 0.0)
    rope_yaw: float = 0.0

    @property
    def object_contact_radius(self) -> float:
        return self.rope_radius


START_CLEARANCE = 0.035
PUSH_OVERSHOOT = 0.13
ROPE_PLACEMENT_MARGIN = 0.05
