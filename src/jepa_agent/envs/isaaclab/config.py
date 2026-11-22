"""Simulator-free configuration for Isaac Lab scenes."""

from __future__ import annotations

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
    scene_camera_eye: tuple[float, float, float] = (1.45, -1.15, 0.95)
    scene_camera_target: tuple[float, float, float] = (0.4, 0.0, 0.25)
    scene_camera_fov: float = 45.0

    @property
    def frame_dt(self) -> float:
        return 1.0 / float(self.fps)

    @property
    def object_contact_radius(self) -> float:
        """Surface radius [m] of the manipulated object, for the contact gate.

        Overridden by task configs; zero means "the gate only has to clear the
        tool", which is the right answer for a scene with no object yet.
        """
        return 0.0

    def __post_init__(self) -> None:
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
