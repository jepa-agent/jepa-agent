"""Simulator-free configuration for Isaac Lab scenes."""

from __future__ import annotations

import math
from dataclasses import dataclass

CONTACT_KE = 60000.0
CONTACT_KD = 15.0
CONTACT_MU = 0.9
CONTACT_MARGIN = 0.001
CONTACT_GAP = 0.002
RIGID_GAP = 0.005
WORKSPACE_X = (0.32, 0.72)
WORKSPACE_Y = (-0.34, 0.34)


@dataclass(frozen=True)
class IsaacLabSceneConfig:
    table_height: float = 0.0
    table_center: tuple[float, float] = (0.52, 0.0)
    table_size: tuple[float, float] = (0.50, 0.78)
    table_thickness: float = 0.045
    table_floor_depth: float = 0.75
    table_edge_margin: float = 0.05
    enable_shadows: bool = True
    light_direction: tuple[float, float, float] = (0.45, 0.55, -1.0)
    tool_length: float = 0.12
    tool_radius: float = 0.008
    world_count: int = 1
    fps: int = 60
    substeps: int = 8
    eef_speed: float = 0.25
    travel_speed: float = 0.25
    contact_gate: float = 0.06
    hover_height: float = 0.12
    push_height: float = 0.005
    settle_frames: int = 60
    mujoco_iterations: int = 12
    mujoco_ls_iterations: int = 50
    ik_iterations: int = 24
    use_cuda_graph: bool = True
    image_size: int = 224
    camera_eye: tuple[float, float, float] = (1.35, -0.75, 1.0)
    camera_target: tuple[float, float, float] = (0.5, 0.0, 0.02)
    camera_fov: float = 26.0
    scene_image_size: int = 448
    scene_camera_eye: tuple[float, float, float] | None = (1.45, -1.15, 0.95)
    scene_camera_target: tuple[float, float, float] | None = (0.4, 0.0, 0.25)
    scene_camera_fov: float | None = 45.0

    @property
    def frame_dt(self) -> float:
        return 1.0 / float(self.fps)

    @property
    def workspace_x(self) -> tuple[float, float]:
        half = 0.5 * self.table_size[0] - self.table_edge_margin
        return self.table_center[0] - half, self.table_center[0] + half

    @property
    def workspace_y(self) -> tuple[float, float]:
        half = 0.5 * self.table_size[1] - self.table_edge_margin
        return self.table_center[1] - half, self.table_center[1] + half

    @property
    def object_contact_radius(self) -> float:
        """Surface radius [m] of the manipulated object, for the contact gate.

        Overridden by task configs; zero means "the gate only has to clear the
        tool", which is the right answer for a scene with no object yet.
        """
        return 0.0

    def __post_init__(self) -> None:
        for name in ("camera_eye", "camera_target", "camera_fov"):
            if getattr(self, "scene_" + name) is None:
                object.__setattr__(self, "scene_" + name, getattr(self, name))
        dimensions = (
            *self.table_center,
            *self.table_size,
            self.table_height,
            self.table_thickness,
            self.table_floor_depth,
            self.table_edge_margin,
            *self.light_direction,
        )
        if not all(math.isfinite(x) for x in dimensions):
            raise ValueError("table and lighting values must be finite")
        if not 0 < self.table_thickness < self.table_floor_depth:
            raise ValueError("table thickness must be positive and less than floor depth")
        if self.table_edge_margin < max(self.tool_radius, self.object_contact_radius):
            raise ValueError("table edge margin must clear the tool and object radii")
        if min(self.table_size) <= 2 * self.table_edge_margin:
            raise ValueError("table must contain a usable workspace")
        if self.light_direction[2] >= 0:
            raise ValueError("light_direction must point down toward the table")
        if self.settle_frames < 0:
            raise ValueError("settle_frames must be non-negative")
        contact_at = self.tool_radius + self.object_contact_radius
        reach = self.travel_speed * self.frame_dt + contact_at
        if self.contact_gate <= reach:
            raise ValueError(
                f"contact_gate={self.contact_gate} must exceed travel_speed * frame_dt + "
                f"tool_radius + object_contact_radius = {reach:.4f}, or the tool can enter "
                "contact in a single fast step"
            )
