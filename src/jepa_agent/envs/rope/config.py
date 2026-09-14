# Rope constants, adapted from DINO-WM's env/deformable_env (MIT) and Newton's
# Franka cable examples (Apache-2.0).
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

CONTACT_KE = 6.0e4
CONTACT_KD = 1.5e1
CONTACT_MU = 0.9
CONTACT_MARGIN = 0.001
CONTACT_GAP = 0.002
RIGID_GAP = 0.005
"""Contact material shared by the rope, the tool and the table.

From Newton's ``example_mujoco_franka_vbd_cable_admm_solver``, which tunes these
for exactly this arrangement (a Franka pushing a segmented payload under ADMM
coupling). Two orders of magnitude stiffer than the softer settings its
proxy-coupled sibling uses, because ADMM resolves robot-payload contact as real
rigid contact from the model's collision pairs rather than through a lagged
deformable proxy.
"""

ROPE_MODELS = ("mujoco_chain", "xpbd_chain", "vbd_cable")
"""The ways this env can model the rope; see :attr:`RopeSceneConfig.rope_model`."""

CHAIN_BEND_STIFFNESS = {"mujoco_chain": 3.0e-3, "xpbd_chain": 1.0e-3, "vbd_cable": 1.0e-3}
"""Per-model default for :attr:`RopeSceneConfig.chain_bend_stiffness` [N.m/rad].

MuJoCo and XPBD apply the hinge spring differently enough that one constant will
not do: at XPBD's 1e-3 the MuJoCo chain folds onto itself in 4 of 5 rollouts.
"""


@dataclass(frozen=True)
class RopeSceneConfig:
    """Every physical knob of the scene, in SI units.

    Defaults put the rope in the middle of the Franka's comfortable reach, with
    224x224 frames and one frame per push primitive.
    """

    # -- rope ---------------------------------------------------------------
    rope_model: str = "mujoco_chain"
    """Which rope model to simulate; one of :data:`ROPE_MODELS`.

    All three discretize the rope into :attr:`rope_segments` capsule bodies and
    share one state *layout*, one metric and one action space. They differ in
    what holds the capsules together and which solver advances them.

    - ``"mujoco_chain"`` (default): rigid links on hinges off a planar root,
      handed to the same :class:`newton.solvers.SolverMuJoCo` that runs the arm.
      There is no second solver and no coupling, which is 2.3x faster per push
      than the alternatives and holds batched (docs/envs/rope.md).
    - ``"xpbd_chain"``: the same articulation, advanced by
      :class:`newton.solvers.SolverXPBD` and coupled to the arm through ADMM.
    - ``"vbd_cable"``: a Cosserat rod (:class:`newton.Rod`) solved by
      :class:`newton.solvers.SolverVBD`, also ADMM-coupled, with real
      stretch/bend/twist stiffness. Richer and physically closer to a real cable,
      at more cost and more parameters to get wrong.

    The chains are the sensible default over the cable because the task is
    planar: out-of-plane freedom represents nothing it can express, and revolute
    joints expose real bending stiffness and a bend-angle cap that a ball joint
    does not.

    **States do not transfer between models** even though the layout matches —
    the orientation half means different things. See docs/envs/rope.md.
    """

    rope_length: float = 0.26
    rope_segments: int = 12
    """Capsule bodies in the rope, for either model.

    Bounded above by capsule geometry, not by taste: a chain link's capsule
    half-height is ``segment_length / 2 - radius``, so segments shorter than
    ``2 * rope_radius`` degenerate to spheres. At 0.26 m and radius 0.008 that
    caps useful counts near 12 (the reference example runs a segment length of
    ~3.2x its radius).
    """
    rope_radius: float = 0.008

    # -- vbd_cable only -----------------------------------------------------
    cable_density: float = 1400.0
    cable_stretch_stiffness: float = 2.0e5
    cable_stretch_damping: float = 2.0e-2
    cable_bend_stiffness: float = 1.0e-3
    """Bending stiffness [N.m^2] of the Cosserat rod; larger is straighter.

    Far below the reference example's 0.08, which is tuned for a 0.42 m payload of
    radius 0.012 that is meant to hold its shape while being carried. At this
    rope's scale 0.08 behaves like a rigid stick: it slides and rotates under a
    push but does not visibly bend, which defeats the point of a deformable env.
    """
    cable_bend_damping_ratio: float = 2.0e-2
    """Bend damping as a fraction of :attr:`cable_bend_stiffness`."""

    # -- xpbd_chain only ----------------------------------------------------
    chain_density: float = 900.0
    chain_joint_friction: float = 0.02
    """Coulomb friction on each hinge, resisting in-plane bending.

    **Honoured only by** ``mujoco_chain`` — see :attr:`chain_slide_friction`. An
    earlier 5-seed comparison here (0.02 vs 1.0) reported a difference under
    ``xpbd_chain``; that was seed noise, since the knob does nothing there.
    """
    chain_bend_stiffness: float | None = None
    """Hinge spring toward straight [N.m/rad] — the chain's real bending stiffness.

    ``None`` resolves to :data:`CHAIN_BEND_STIFFNESS` for the model in use, which
    is the only constant the two chain solvers genuinely disagree on: MuJoCo needs
    ~3x XPBD's to resist folding. A revolute joint exposes this (and
    :attr:`chain_bend_limit`); the ball joint it replaced exposed neither, which
    left joint friction as the only bending knob, and friction resists unfolding
    as much as folding.

    The hinges are vertical, so gravity exerts no torque about them: on a flat
    table this stiffness and the hinge friction are the *only* things resisting
    the pusher, which makes it the single most important knob for how rope-like
    the chain behaves — and its whole useful range spans well under two orders of
    magnitude. Measured over 5 seeds x 8 pushes as median end-to-end distance over
    rope length (0.9167 = perfectly straight), with the count of rollouts that
    folded onto themselves:

    | stiffness | mujoco_chain | xpbd_chain |
    |---|---|---|
    | 1e-3 | 0.257, folded 4/5 | 0.855, folded 0/5 (**xpbd default**) |
    | 3e-3 | 0.672, folded 0/5 (**mujoco default**) | 0.883, folded 0/5 |
    | 1e-2 | 0.912, rigid | ~0.91, rigid, one seed non-finite |
    | 5e-2 | 0.917, a rigid stick | 0.917, a rigid stick |

    Above ~3e-3 the rope stops being a rope. Do not raise this without rechecking
    both numbers against the straight-rope reference — a value that merely looks
    stiffer is easy to confuse with one that has stopped deforming at all.
    """

    chain_bend_damping: float = 1.0e-3
    chain_bend_limit: float = 0.7
    """Hard cap on each hinge angle [rad]. A real rope has a minimum bend radius;
    without a cap the chain can fold back on itself at a single joint. At 0.7 rad
    (40 deg) per hinge the rope can still coil right around, it just cannot kink."""

    chain_slide_friction: float = 0.4
    """Coulomb friction [N] on the planar root's two linear axes.

    Stands in for table friction, which the planar root otherwise removes:
    holding the rope at a fixed height kinematically means it never presses into
    the table, so there is no normal force and no Coulomb friction from it. 0.4 N
    is roughly the real thing — the rope weighs ~0.05 kg, so mu 0.9 against the
    table would give ~0.47 N.

    **Honoured only by** ``mujoco_chain``. Newton 1.6's joint-feature table lists
    ``joint_friction`` as unsupported by XPBD, and the ADMM coupler reads it only
    for joints bridging two entries, which no rope joint is. Measured over one
    push from a fixed start, against a ~0.5 mm run-to-run floor: zeroing this and
    :attr:`chain_joint_friction` moves the result 13.9 mm under ``mujoco_chain``
    and 3.9 mm under ``xpbd_chain`` — i.e. nothing.
    """

    chain_slide_damping: float = 1.0
    """Viscous damping on the planar root's two linear axes.

    Same story as :attr:`chain_slide_friction`: ``JointDofConfig.damping`` lands
    in ``Model.joint_damping``, which XPBD never reads — it reads only
    ``joint_target_ke/kd``. Live under ``mujoco_chain`` (7.3 mm at 100x), dead
    under ``xpbd_chain`` (1.4 mm, at the noise floor).

    With the rope confined to 14 DOF (3 root + 11 hinge), damping the root's
    translation and every hinge covers the whole configuration space, so under
    ``mujoco_chain`` nothing glides on forever. What arrests an ``xpbd_chain``
    rope after a push is therefore *not* these knobs, and has not been identified.
    """

    chain_capsule_overlap: float = 0.5
    """How far each link's capsule extends past its segment, in radii.

    At 0 the capsules exactly abut and the rope renders as a string of separate
    beads; overlapping them makes one continuous tube. Kept well under 1 because
    capsule inertia is computed from its own volume, so overlap inflates the
    rope's mass.
    """
    """Ball-joint friction between links. This is the chain's only bending
    resistance — with none, the rope is a limp string that keeps whatever shape
    it is pushed into."""

    # -- placement ----------------------------------------------------------
    rope_center: tuple[float, float] = (0.50, 0.0)
    rope_yaw: float = 0.0
    table_height: float = 0.0

    # -- tool ---------------------------------------------------------------
    tool_length: float = 0.12
    tool_radius: float = 0.008

    # -- batching -----------------------------------------------------------
    world_count: int = 1
    """Independent environments simulated in one Newton model.

    Worth doing because frame cost is **kernel-dispatch bound**, not work bound:
    it is flat from 4 to 96 rope bodies, so the kernels are running on a handful
    of elements when they could run on N times as many for the same launches.
    Every world gets its own arm, tool and rope and shares the ground plane.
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
    """Tool-tip speed [m/s] while the tool is within :attr:`contact_gate` of the rope."""
    travel_speed: float = 0.25
    """Tool-tip speed [m/s] while the tool is further than :attr:`contact_gate`
    from the rope. Defaults to :attr:`eef_speed`, i.e. off.

    A push spends ~83% of its frames moving the arm through empty air — across the
    table to the start point, down, and back up — where no contact exists and tool
    speed therefore cannot affect the rope. At ``eef_speed`` that is 4.2 mm of
    travel per simulated frame, so covering the clear stretches faster is worth
    2.3x the frames of a push (measured: 224 -> 98).

    It is off by default because the arm cannot cash the cheque. Its PD tracking
    lags a commanded target by ~0.18 s x speed, so at 1.0 m/s the tool trails by
    up to 17 cm; the target then crosses the gate and slows while the real tool,
    still far behind and carrying speed, catches up and strikes the rope at
    several times the intended contact speed. That drove the sim non-finite
    reproducibly. Raising this needs the tool re-synced to the target before the
    gate is crossed, not just a smaller number (docs/envs/rope.md).
    """
    contact_gate: float = 0.06
    """Tool-to-rope distance [m] below which the tool moves at :attr:`eef_speed`.

    Contact begins at ``tool_radius + rope_radius`` (16 mm); the gate must clear
    that by more than one fast step, so the tool can never jump from 'clear'
    straight into contact — :meth:`__post_init__` enforces it.
    """
    hover_height: float = 0.12
    """Tip height [m] above the table when travelling between pushes."""
    push_height: float = 0.005
    """Tip height [m] above the table during the sweep; below the rope radius so
    the tool's shaft, not its cap, does the pushing."""
    settle_frames: int = 20
    """Frames simulated with the arm parked after each push, so the observation
    is taken with the rope at rest; episodes are quasi-static."""

    # -- solvers ------------------------------------------------------------
    vbd_iterations: int = 8
    xpbd_iterations: int = 8
    xpbd_joint_linear_relaxation: float = 0.9
    xpbd_joint_angular_relaxation: float = 0.5
    admm_iterations: int = 2
    """ADMM coupling iterations per substep — **the dominant cost in this env**.

    A frame costs about ``substeps * admm_iterations * (xpbd_iterations * 19us +
    0.25ms)``: the rope solver runs *inside* the coupling loop, so these three
    numbers multiply. The arm is absent from that formula because it is free —
    :attr:`mujoco_iterations` and :attr:`mujoco_ls_iterations` measure as 0% of a
    frame. Rendering is free too, at 0.65 ms per 224x224 frame.

    Measured over 5 seeds x 4 pushes from identical starts with identical
    actions, scored as median Chamfer after one push against the old
    16/5/16 default (substeps/admm/xpbd):

    | substeps/admm/xpbd | s/push | divergence |
    |---|---|---|
    | 32/8/16 (2.4x MORE work) | 32.4 | 0.0091 |
    | 16/5/16 (the old default) | 10.26 | reference |
    | **8/2/8 (default)** | **1.91** | 0.0161 |
    | 8/1/8 | 1.21 | 0.0180 |

    Read the first row first: spending 2.4x more than the old default still moves
    the rope 9 mm, so ~1 cm is this simulation's own resolution and
    ``SUCCESS_CHAMFER_M`` is only twice it. Every cheaper setting then lands on a
    10-18 mm plateau — leaving the old trajectory costs ~1.5 cm and going further
    costs almost nothing more, because the differences concentrate in pushes
    whose contact is a bifurcation under any perturbation. Run-to-run noise is
    0.6 mm: the solvers accumulate with atomics, so reruns are not bit-identical.

    8/1/8 is 1.6x faster again at no measured cost. It is not the default only
    because one ADMM pass leaves no convergence margin for contact states that
    20 pushes never visited. And these numbers size the speed/fidelity trade —
    they do not certify the dynamics *distribution*, so re-check across many more
    seeds before collecting a dataset at a cheaper budget (docs/envs/rope.md).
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
    """Capture one frame's IK + substep loop into a CUDA graph. Roughly halves
    wall time; falls back to eager launches on CPU or if capture fails."""

    # -- cameras ------------------------------------------------------------
    image_size: int = 224
    camera_eye: tuple[float, float, float] = (1.35, -0.75, 1.00)
    camera_target: tuple[float, float, float] = (0.50, 0.0, 0.02)
    camera_fov: float = 26.0
    """Observation camera: a 41-degree three-quarter view from the far side of the
    table, looking back past the rope towards the arm.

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

    def __post_init__(self) -> None:
        if self.rope_model not in ROPE_MODELS:
            raise ValueError(
                f"unknown rope_model {self.rope_model!r}; expected one of {ROPE_MODELS}"
            )
        if self.chain_bend_stiffness is None:
            object.__setattr__(self, "chain_bend_stiffness", CHAIN_BEND_STIFFNESS[self.rope_model])
        # The gate has to absorb a whole fast step and still leave the tool clear
        # of the rope, or a push could cross from 'clear' into contact in one
        # 17 mm jump — which is exactly the physics the gate exists to protect.
        contact_at = self.tool_radius + self.rope_radius
        reach = self.travel_speed * self.frame_dt + contact_at
        if self.contact_gate <= reach:
            raise ValueError(
                f"contact_gate={self.contact_gate} must exceed travel_speed * frame_dt + "
                f"tool_radius + rope_radius = {reach:.4f}, or the tool can enter contact "
                "in a single fast step"
            )

    @property
    def frame_dt(self) -> float:
        return 1.0 / float(self.fps)


WORKSPACE_X = (0.32, 0.72)
WORKSPACE_Y = (-0.34, 0.34)
"""Reachable table region [m] for the tool tip: both endpoints of a push action
are clamped here, inside the FR3's comfortable radial reach so IK never saturates
the joint limits mid-sweep.

Measured, not guessed: commanding the tool tip across the table and reading back
its tracking error puts the usable planar region at x >= 0.32 (nearer the base
the arm folds on itself) and radius <= ~0.80 m; the far corner (0.72, 0.34) is
0.796. A real arm's reach, not a simulator's world size, is what sets this.

Both spans must exceed ``rope_length``, or a rope laid along the short axis
cannot be placed inside the box at all. Comfortably exceed it, in fact — see
``ROPE_PLACEMENT_MARGIN``.
"""

START_CLEARANCE = 0.035
"""Minimum distance [m] from a push's start point to every rope segment, so the
tool never starts inside it. Comfortably exceeds the tool radius plus the rope
radius (0.008 + 0.008).
"""

PUSH_OVERSHOOT = 0.13
"""How far [m] past the aimed-at rope segment a sweep ends. The sweep is aimed
*through* the rope, which is what makes random actions actually move it."""


ROPE_PLACEMENT_MARGIN = 0.05
"""How far inside the action box [m] a sampled start or goal rope must stay.

Actions are aimed *through* the rope from a start point beside it, so the tool
needs somewhere to stand on every side. A rope placed hard against the boundary
can only be approached from one side, and every push then drives it further out
until no valid action exists at all — random rollouts ratchet the rope into a
corner and stall. The margin reserves approach room; it does not prevent the rope
being *pushed* to the boundary later, which is a real state this env can reach.
"""
