# Rope constants, adapted from DINO-WM's env/deformable_env (MIT) and Newton's
# Franka cable examples (Apache-2.0).
"""Physical constants and the scene configuration for the rope env.

The arm, the table, the cameras and the solve are configured by
:class:`~jepa_agent.envs.newton.config.NewtonSceneConfig`; this adds the rope.

Kept free of Newton and Warp imports on purpose: :class:`RopeAgentEnv` takes its
knobs at construction time and must stay importable (and its ``evaluate``
runnable) on a machine with no simulator — see :mod:`jepa_agent.envs.core`.
"""

from __future__ import annotations

from dataclasses import dataclass

from jepa_agent.envs.newton.config import NewtonSceneConfig

ROPE_MODELS = ("mujoco_chain", "xpbd_chain", "vbd_cable")
"""The ways this env can model the rope; see :attr:`RopeSceneConfig.rope_model`."""

CHAIN_BEND_STIFFNESS = {"mujoco_chain": 3.0e-3, "xpbd_chain": 1.0e-3, "vbd_cable": 1.0e-3}
"""Per-model default for :attr:`RopeSceneConfig.chain_bend_stiffness` [N.m/rad].

MuJoCo and XPBD apply the hinge spring differently enough that one constant will
not do: at XPBD's 1e-3 the MuJoCo chain folds onto itself in 4 of 5 rollouts.
"""


@dataclass(frozen=True)
class RopeSceneConfig(NewtonSceneConfig):
    """Every physical knob of the rope, in SI units, on top of the scene's.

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
      There is no second solver and no coupling, which is 2.3x cheaper per frame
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

    # -- chain models (mujoco_chain, xpbd_chain) ----------------------------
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

    # -- placement ----------------------------------------------------------
    rope_center: tuple[float, float] = (0.50, 0.0)
    rope_yaw: float = 0.0

    # -- rope solvers (the ADMM-coupled models only) ------------------------
    vbd_iterations: int = 8
    xpbd_iterations: int = 8
    xpbd_joint_linear_relaxation: float = 0.9
    xpbd_joint_angular_relaxation: float = 0.5

    @property
    def object_contact_radius(self) -> float:
        return self.rope_radius

    def __post_init__(self) -> None:
        if self.rope_model not in ROPE_MODELS:
            raise ValueError(
                f"unknown rope_model {self.rope_model!r}; expected one of {ROPE_MODELS}"
            )
        if self.chain_bend_stiffness is None:
            object.__setattr__(self, "chain_bend_stiffness", CHAIN_BEND_STIFFNESS[self.rope_model])
        super().__post_init__()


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
