"""Distribution-shift specifications.

The four evaluation axes as typed frozen dataclasses. New shift axes get their
own dataclass here and a field on :class:`ShiftSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShapeShift:
    """Object-shape shift (PushT block: "T", "I", "L", "Z", "square", "small_tee")."""

    shape: str


@dataclass(frozen=True)
class VisualShift:
    """Appearance shift: named colors and/or an image corruption ("blur", "snp1", ...)."""

    color: str | None = None
    agent_color: str | None = None
    goal_color: str | None = None
    corruption: str | None = None


@dataclass(frozen=True)
class DynamicsShift:
    """Physics shift, consumed at MJCF build time (geom density, joint damping)."""

    density_scale: float = 1.0
    damping_scale: float = 1.0


@dataclass(frozen=True)
class LayoutShift:
    """World-layout shift; each env consumes the fields it understands.

    Mazes take a maze-spec string of the D4RL grid dialect; the two-room env
    takes wall/door pixel locations.
    """

    maze_spec: str | None = None
    wall_location: int | None = None
    door_location: int | None = None


@dataclass(frozen=True)
class ShiftSpec:
    """Typed bundle of the shift axes; ``None`` means unshifted.

    Envs declare the axes they support (``BaseEnvWrapper.SUPPORTED_SHIFT_AXES``)
    and constructing an env with an unsupported axis raises immediately.
    """

    shape: ShapeShift | None = None
    visual: VisualShift | None = None
    dynamics: DynamicsShift | None = None
    layout: LayoutShift | None = None

    @property
    def axes(self) -> tuple[str, ...]:
        """Names of the axes that are set on this spec."""
        return tuple(
            name
            for name in ("shape", "visual", "dynamics", "layout")
            if getattr(self, name) is not None
        )
