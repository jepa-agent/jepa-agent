# Physical constants rescaled from DINO-WM's env/deformable_env conf/env/rope.yaml
# (https://dino-wm.github.io/, MIT) and Newton's Franka cable example (Apache-2.0).
"""Physical constants and the scene configuration for the rope env.

Kept free of Newton and Warp imports on purpose: :class:`RopeAgentEnv` takes its
knobs at construction time and must stay importable (and its ``evaluate``
runnable) on a machine with no simulator — see :mod:`jepa_agent.envs.core`.
"""

from __future__ import annotations

from dataclasses import dataclass

# Home configuration: 7 arm joints + 2 fingers. The fingers are commanded shut —
# the tool does the pushing, and open fingers would drag through the rope.
FRANKA_HOME = (
    0.0,
    -0.3,
    0.0,
    -2.2,
    0.0,
    1.95,
    0.785,
    0.0,
    0.0,
)

HAND_TO_FINGERTIP = 0.1034
"""Distance [m] from the ``fr3_hand`` body frame to the fingertips, along local +Z."""

CONTACT_KE = 1.0e3
CONTACT_KD = 1.0e-1
"""Contact stiffness/damping shared by the rope, the tool and the table.

From Newton's Franka-cable example (IsaacLab-derived). A rope this thin needs the
soft contact model; stiffer values ring and eject segments.
"""


@dataclass(frozen=True)
class RopeSceneConfig:
    """Every physical knob of the scene, in SI units.

    Defaults put a 40 cm rope in the middle of the Franka's comfortable reach and
    reproduce DINO-WM's framing (224x224, one frame per push primitive).
    """

    # -- rope ---------------------------------------------------------------
    rope_length: float = 0.26
    rope_segments: int = 20
    rope_radius: float = 0.008
    rope_density: float = 100.0
    stretch_stiffness: float = 1.0e2
    bend_stiffness: float = 4.0e-4
    """Bending stiffness [N.m^2]. The analogue of DINO-WM's ``stiffness: 0.8``
    knob; larger values give a stiffer, straighter rope."""

    # -- placement ----------------------------------------------------------
    rope_center: tuple[float, float] = (0.50, 0.0)
    rope_yaw: float = 0.0
    table_height: float = 0.0

    # -- tool ---------------------------------------------------------------
    tool_length: float = 0.12
    tool_radius: float = 0.008

    # -- control ------------------------------------------------------------
    fps: int = 60
    substeps: int = 10
    eef_speed: float = 0.25
    """Tool-tip speed [m/s] along the push waypoints."""
    hover_height: float = 0.12
    """Tip height [m] above the table when travelling between pushes."""
    push_height: float = 0.005
    """Tip height [m] above the table during the sweep; below the rope radius so
    the tool's shaft, not its cap, does the pushing."""
    settle_frames: int = 20
    """Frames simulated with the arm parked after each push, so the observation
    is taken with the rope at rest (DINO-WM's episodes are quasi-static)."""

    # -- solvers ------------------------------------------------------------
    vbd_iterations: int = 20
    mujoco_iterations: int = 100
    mujoco_ls_iterations: int = 50
    ik_iterations: int = 24
    use_cuda_graph: bool = True
    """Capture one frame's IK + substep loop into a CUDA graph. Roughly halves
    wall time; falls back to eager launches on CPU or if capture fails."""

    # -- cameras ------------------------------------------------------------
    image_size: int = 224
    camera_eye: tuple[float, float, float] = (1.35, -0.75, 1.00)
    camera_target: tuple[float, float, float] = (0.50, 0.0, 0.02)
    camera_fov: float = 26.0
    """Observation camera: a 41-degree three-quarter view from the far side of the
    table, looking back past the rope towards the arm — DINO-WM's angled
    ``camera_view: 1``, not its top view.

    Three constraints fix it, and they rule out the obvious choices. It must not
    sit on the rope's own axis: a rope seen end-on is one line, and the world
    model would have nothing to predict. It must not sit at shoulder height on
    the arm's side, where the upper links sweep through frame. And it must not
    look straight down, which is the tempting choice for a planar task: the hand
    is then directly between the camera and the rope for the whole sweep — the
    exact moment the observation matters most — and no amount of pulling the
    camera back fixes that. Viewed obliquely from the far side the hand projects
    *above* the rope instead of onto it, and the rope stays legible throughout
    the push (compared side by side at the worst-case frame). It is then set back
    to ~1.5 m with a correspondingly narrow field of view: the workspace reaches
    to x = 0.72 m, and from closer in the hand passes near enough to the lens at
    the far edge of a sweep to swamp the frame."""
    scene_image_size: int = 448
    scene_camera_eye: tuple[float, float, float] = (1.45, -1.15, 0.95)
    scene_camera_target: tuple[float, float, float] = (0.40, 0.0, 0.25)
    scene_camera_fov: float = 45.0
    """Wide camera for videos only: far enough back to keep the whole arm in frame."""

    @property
    def frame_dt(self) -> float:
        return 1.0 / float(self.fps)


WORKSPACE_X = (0.32, 0.72)
WORKSPACE_Y = (-0.34, 0.34)
"""Reachable table region [m] for the tool tip: both endpoints of a push action
are clamped here. Chosen inside the Franka FR3's comfortable radial reach so IK
never saturates the joint limits mid-sweep.

This is where DINO-WM's PyFlex ``action_space: 4`` goes. That number is in FleX
units, not metres, and its box is 8x8 around a 2.5-long rope — about 3x the rope
length per side. The metric box here is 0.40 x 0.68 m around a 0.26 m rope, tighter because a
real arm's reach, not a simulator's world size, is the limit. The bounds were
measured, not guessed: commanding the tool tip across the table and reading back
its tracking error puts the FR3's usable planar region at x >= 0.32 (nearer the
base the arm folds) and radius <= ~0.80 m; the far corner (0.72, 0.34) is 0.796.

Both spans must exceed ``rope_length``, or a rope laid along the short axis
cannot be placed inside the box at all. Comfortably exceed it, in fact — see
``ROPE_PLACEMENT_MARGIN``.
"""

START_CLEARANCE = 0.035
"""Minimum distance [m] from a push's start point to every rope segment.

DINO-WM rejects start points within 0.2 FleX units of the rope so the pusher
never spawns inside it. 0.04 m is that constraint at this scale, and comfortably
exceeds the tool radius plus the rope radius (0.008 + 0.008).
"""

PUSH_OVERSHOOT = 0.13
"""How far [m] past the aimed-at rope segment a sweep ends (DINO-WM's 1.0 FleX
units). The sweep is aimed *through* the rope, which is what makes uniformly
random actions actually move it."""


ROPE_PLACEMENT_MARGIN = 0.05
"""How far inside the action box [m] a sampled start or goal rope must stay.

Actions are aimed *through* the rope from a start point beside it, so the tool
needs somewhere to stand on every side. A rope placed hard against the boundary
can only be approached from one side, and every push then drives it further out
until no valid action exists at all — random rollouts ratchet the rope into a
corner and stall. The margin reserves approach room; it does not prevent the rope
being *pushed* to the boundary later, which is a real state this env can reach.
"""
