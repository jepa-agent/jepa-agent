"""Planar rope chain configuration, shared by scalar and batched wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from jepa_agent.envs.isaaclab.config import IsaacLabSceneConfig


@dataclass(frozen=True)
class RopeSceneConfig(IsaacLabSceneConfig):
    camera_eye: tuple[float, float, float] = (0.95, -0.50, 0.85)
    camera_target: tuple[float, float, float] = (0.52, -0.04, -0.25)
    camera_fov: float = 56.0
    scene_camera_eye: tuple[float, float, float] | None = None
    scene_camera_target: tuple[float, float, float] | None = None
    scene_camera_fov: float | None = None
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

    def __post_init__(self) -> None:
        super().__post_init__()
        usable = min(self.table_size) - 2 * self.table_edge_margin
        if usable < self.rope_length + 2 * (ROPE_PLACEMENT_MARGIN + self.rope_radius):
            raise ValueError("rope must fit in the table workspace with approach room")


START_CLEARANCE = 0.035
PUSH_OVERSHOOT = 0.13
ROPE_PLACEMENT_MARGIN = 0.05
