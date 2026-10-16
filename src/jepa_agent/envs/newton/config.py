# Solver stack, contact material and camera arrangement from Newton's Franka
# cable examples (Apache-2.0, The Newton Developers).
"""Engine-level configuration for every scene in this package.

Kept free of Newton and Warp imports on purpose: an :class:`AgentEnv` built on
:class:`~jepa_agent.envs.newton.scene.NewtonScene` takes its knobs at
construction time and must stay importable — and its pure ``evaluate`` runnable —
on a machine with no simulator (see :mod:`jepa_agent.envs.core`).

Everything here describes the arm, the table, the cameras and the solve. What is
being manipulated lives in a subclass, one per task (``rope/config.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

CONTACT_KE = 6.0e4
CONTACT_KD = 1.5e1
CONTACT_MU = 0.9
CONTACT_MARGIN = 0.001
CONTACT_GAP = 0.002
RIGID_GAP = 0.005
"""Contact material shared by the manipulated object, the tool and the table.

From Newton's ``example_mujoco_franka_vbd_cable_admm_solver``, which tunes these
for exactly this arrangement (a Franka pushing a segmented payload under ADMM
coupling). Two orders of magnitude stiffer than the softer settings its
proxy-coupled sibling uses, because ADMM resolves robot-payload contact as real
rigid contact from the model's collision pairs rather than through a lagged
deformable proxy.
"""


WORKSPACE_X = (0.32, 0.72)
WORKSPACE_Y = (-0.34, 0.34)
"""Reachable table region [m] for the tool tip: both endpoints of a push action
are clamped here, inside the FR3's comfortable radial reach so IK never saturates
the joint limits mid-sweep.

Measured, not guessed: commanding the tool tip across the table and reading back
its tracking error puts the usable planar region at x >= 0.32 (nearer the base
the arm folds on itself) and radius <= ~0.80 m; the far corner (0.72, 0.34) is
0.796. A real arm's reach, not a simulator's world size, is what sets this.
"""


@dataclass(frozen=True)
class NewtonSceneConfig:
    """Every knob of the arm, the table, the solve and the cameras, in SI units.

    Task configs subclass this and add their object's knobs; dataclass
    inheritance puts the engine fields first, and every field here has a default,
    so a subclass is free to add its own.
    """

    table_height: float = 0.0

    # -- tool ---------------------------------------------------------------
    tool_length: float = 0.12
    tool_radius: float = 0.008

    # -- batching -----------------------------------------------------------
    world_count: int = 1
    """Independent environments simulated in one Newton model.

    Worth doing because frame cost is **kernel-dispatch bound**, not work bound:
    it is flat from 4 to 96 object bodies, so the kernels are running on a
    handful of elements when they could run on N times as many for the same
    launches. Every world gets its own arm and tool and shares the ground plane.
    """

    # -- control ------------------------------------------------------------
    fps: int = 60
    substeps: int = 8
    """Solver substeps per rendered frame; must stay even, because CUDA graph
    capture swaps the state double-buffer once per substep.

    Frame cost is exactly linear in this. See :attr:`admm_iterations` for the
    measured trade that set it and the two solver-iteration counts.
    """
    eef_speed: float = 0.25
    """Tool-tip speed [m/s] while the tool is within :attr:`contact_gate` of the
    manipulated object."""
    travel_speed: float = 0.25
    """Tool-tip speed [m/s] while the tool is further than :attr:`contact_gate`
    from the object. Defaults to :attr:`eef_speed`, i.e. off.

    A push spends ~83% of its frames moving the arm through empty air — across the
    table to the start point, down, back up and home — where no contact exists and
    tool speed therefore cannot affect the object. At ``eef_speed`` that is 4.2 mm
    of travel per simulated frame, so covering the clear stretches faster is worth
    2.3x the frames of a push (measured: 224 -> 98).

    It is off by default because the arm cannot cash the cheque. Its PD tracking
    lags a commanded target by ~0.18 s x speed, so at 1.0 m/s the tool trails by
    up to 17 cm; the target then crosses the gate and slows while the real tool,
    still far behind and carrying speed, catches up and strikes at several times
    the intended contact speed. That drove the sim non-finite reproducibly.
    Raising this needs the tool re-synced to the target before the gate is
    crossed, not just a smaller number (docs/envs/rope.md).
    """
    contact_gate: float = 0.06
    """Tool-to-object distance [m] below which the tool moves at :attr:`eef_speed`.

    Contact begins at ``tool_radius + object_contact_radius``; the gate must clear
    that by more than one fast step, so the tool can never jump from 'clear'
    straight into contact — :meth:`__post_init__` enforces it.
    """
    hover_height: float = 0.12
    """Tip height [m] above the table when travelling between pushes."""
    push_height: float = 0.005
    """Tip height [m] above the table during the sweep; below the object radius so
    the tool's shaft, not its cap, does the pushing."""
    settle_frames: int = 60
    """Frames simulated with the arm held at home after each push, so the
    observation is taken with the scene at rest; episodes are quasi-static.

    Sized by the arm, not the object. The tool's IK target is back at home by the
    end of the push, but the joint controller lags it: measured 6.7 mm of
    residual tip error after 20 held frames, 1.3 mm after 40, 0.3 mm after 60.
    Six millimetres is about one pixel of the observation camera and it points
    along the push that just happened, so it would leak the last action into the
    frame; 0.3 mm does not."""

    # -- solvers ------------------------------------------------------------
    admm_iterations: int = 2
    """ADMM coupling iterations per substep — **the dominant cost of the coupled
    object models**, and unused when the object rides the arm's own MuJoCo solver.

    With a second solver, a frame costs about ``substeps * admm_iterations *
    (object_iterations * 19us + 0.25ms)``: the object's solver runs *inside* the
    coupling loop, so these three numbers multiply. The arm is absent from that
    formula because it is free — :attr:`mujoco_iterations` and
    :attr:`mujoco_ls_iterations` measure as 0% of a frame. Rendering is free too,
    at 0.65 ms per 224x224 frame.

    Measured over 5 seeds x 4 pushes from identical starts with identical
    actions, scored as median Chamfer after one push against the old
    16/5/16 default (substeps/admm/xpbd):

    | substeps/admm/xpbd | relative cost | divergence |
    |---|---|---|
    | 32/8/16 (2.4x MORE work) | 17.0 | 0.0091 |
    | 16/5/16 (the old default) | 5.4 | reference |
    | **8/2/8 (default)** | **1.0** | 0.0161 |
    | 8/1/8 | 0.63 | 0.0180 |

    Read the first row first: spending 2.4x more than the old default still moves
    the answer by 9 mm, so ~1 cm is this sim's own resolution and the 2 cm success
    threshold is only twice it. Against that floor the default's 16 mm is a
    5.4x speedup for less than one resolution unit, and going further to 8/1/8 is
    1.6x faster again at no measured cost. It is not the default only because a
    single ADMM iteration leaves no margin for a harder contact than these seeds
    produced.
    """
    admm_rho: float = 200.0
    """ADMM penalty parameter."""
    admm_gamma: float = 0.001
    """ADMM proximal metric scale."""
    admm_baumgarte: float = 0.5
    """Fraction of position error corrected per ADMM solve."""
    mujoco_iterations: int = 12
    mujoco_ls_iterations: int = 50
    ik_iterations: int = 24
    use_cuda_graph: bool = True
    """Capture one frame's IK + substep loop into a CUDA graph, about 12-16x faster
    per frame than eager launches for every rope model (docs/envs/rope.md, "Cost per
    frame"). Falls back to eager launches on CPU or if capture fails."""

    # -- cameras ------------------------------------------------------------
    image_size: int = 224
    camera_eye: tuple[float, float, float] = (1.35, -0.75, 1.00)
    camera_target: tuple[float, float, float] = (0.50, 0.0, 0.02)
    camera_fov: float = 26.0
    """Observation camera: a 41-degree three-quarter view from the far side of the
    table, looking back past the object towards the arm.

    Three constraints fix it, and they rule out the obvious choices. It must not
    sit on a rope's own axis: a rope seen end-on is one line, and the world model
    would have nothing to predict. It must not sit at shoulder height on the arm's
    side, where the upper links sweep through frame. And it must not look straight
    down, which is the tempting choice for a planar task: the hand is then
    directly between the camera and the object for the whole sweep — the exact
    moment the observation matters most — and no amount of pulling the camera back
    fixes that. Viewed obliquely from the far side the hand projects *above* the
    object instead of onto it, and the object stays legible throughout the push
    (compared side by side at the worst-case frame). It is then set back to ~1.5 m
    with a correspondingly narrow field of view: the workspace reaches to
    x = 0.72 m, and from closer in the hand passes near enough to the lens at the
    far edge of a sweep to swamp the frame."""
    scene_image_size: int = 448
    scene_camera_eye: tuple[float, float, float] = (1.45, -1.15, 0.95)
    scene_camera_target: tuple[float, float, float] = (0.40, 0.0, 0.25)
    scene_camera_fov: float = 45.0
    """Wide camera for videos only: far enough back to keep the whole arm in frame."""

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
        # The gate has to absorb a whole fast step and still leave the tool clear
        # of the object, or a push could cross from 'clear' into contact in one
        # 17 mm jump — which is exactly the physics the gate exists to protect.
        contact_at = self.tool_radius + self.object_contact_radius
        reach = self.travel_speed * self.frame_dt + contact_at
        if self.contact_gate <= reach:
            raise ValueError(
                f"contact_gate={self.contact_gate} must exceed travel_speed * frame_dt + "
                f"tool_radius + object_contact_radius = {reach:.4f}, or the tool can enter "
                "contact in a single fast step"
            )
