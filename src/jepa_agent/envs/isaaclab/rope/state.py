# Rope state layout, Chamfer metric, goal transform and push-action sampler,
# adapted from DINO-WM's env/deformable_env (MIT).
"""Rope state vectors, goal sampling, and the success criterion — pure numpy.

Nothing here imports Newton or Warp: :meth:`RopeAgentEnv.evaluate` must score
stored states without booting a simulator (see :mod:`jepa_agent.envs.core`), and
the dataset/reward paths score offline.

State layout mirrors what the simulator needs to be restored: the pose of every
rope segment body, ``(n_segments, 7)`` as ``(px, py, pz, qx, qy, qz, qw)``,
flattened. The success criterion reads only the positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_agent.envs.isaaclab.rope.config import (
    PUSH_OVERSHOOT,
    ROPE_PLACEMENT_MARGIN,
    START_CLEARANCE,
    RopeSceneConfig,
)

STATE_STRIDE = 7
"""Per-segment state entries: 3 position + 4 quaternion (x, y, z, w)."""


@dataclass(frozen=True)
class RopeTaskSpec:
    """Default 12-segment dataset widths; custom rope_segments need a matching spec."""

    state_dim: int = RopeSceneConfig().rope_segments * STATE_STRIDE
    action_dim: int = 4
    proprio_dim: int = 1


ROPE_SPEC = RopeTaskSpec()

SUCCESS_CHAMFER_M = 0.02
"""Success threshold on the symmetric Chamfer distance [m]; see docs/envs/rope.md.

2 cm is about three rope radii and 5% of the rope length — the scale at which
two rope configurations read as the same shape in the 224x224 frame.
"""


def unpack(state: np.ndarray) -> np.ndarray:
    """``(n * 7,)`` flat state -> ``(n, 7)`` per-segment poses."""
    flat = np.asarray(state, dtype=np.float32).reshape(-1)
    if flat.size % STATE_STRIDE:
        raise ValueError(
            f"rope state size {flat.size} is not a multiple of {STATE_STRIDE} "
            "(px, py, pz, qx, qy, qz, qw per segment)"
        )
    return flat.reshape(-1, STATE_STRIDE)


def pack(poses: np.ndarray) -> np.ndarray:
    """``(n, 7)`` per-segment poses -> ``(n * 7,)`` flat state."""
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] != STATE_STRIDE:
        raise ValueError(f"expected poses (n, {STATE_STRIDE}), got {poses.shape}")
    return poses.reshape(-1).astype(np.float32)


def positions(state: np.ndarray) -> np.ndarray:
    """The rope's point cloud: ``(n, 3)`` segment-centre positions."""
    return unpack(state)[:, :3]


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance [m] between two ``(n, 3)`` point clouds.

    Mean nearest-neighbour distance in both directions, summed.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.size == 0 or b.size == 0:
        raise ValueError("chamfer_distance needs two non-empty point clouds")
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(dist.min(axis=1).mean() + dist.min(axis=0).mean())


def placement_bounds(
    half_extent: np.ndarray, *, config: RopeSceneConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Centre bounds keeping a rope of the given half-extent inside the action box
    with ``ROPE_PLACEMENT_MARGIN`` of approach room on every side.

    Rejects a rope too large for the table rather than placing it over the edge.
    """
    cfg = config or RopeSceneConfig()
    box_low = np.array([cfg.workspace_x[0], cfg.workspace_y[0]]) + ROPE_PLACEMENT_MARGIN
    box_high = np.array([cfg.workspace_x[1], cfg.workspace_y[1]]) - ROPE_PLACEMENT_MARGIN
    low, high = box_low + half_extent, box_high - half_extent
    if not np.isfinite(half_extent).all() or np.any(np.asarray(half_extent) < 0):
        raise ValueError("rope extent must be finite and non-negative")
    if np.any(low > high):
        raise ValueError("rope does not fit in the table workspace")
    return low, high


def random_start_placement(
    seed: int, base_state: np.ndarray, rope_length: float, *, config: RopeSceneConfig | None = None
) -> np.ndarray:
    """Place the build-pose rope at a random in-plane pose inside the workspace.

    Pure: the caller simulates the result to settle it. A yaw in ``[0, pi)`` — a
    rope is symmetric end-for-end, so the other half-turn adds nothing — and a
    centre far enough inside the workspace that the whole rope fits.
    """
    rng = np.random.default_rng(int(seed))
    cfg = config or RopeSceneConfig()
    yaw = float(rng.uniform(0.0, np.pi))
    rotated = transform_state(base_state, yaw, (0.0, 0.0))
    cloud = positions(rotated)[:, :2]
    padding = 0.5 * rope_length / cfg.rope_segments + cfg.rope_radius
    half = 0.5 * (cloud.max(axis=0) - cloud.min(axis=0)) + padding
    low, high = placement_bounds(half, config=cfg)
    centre = rng.uniform(low, high)
    current = 0.5 * (cloud.max(axis=0) + cloud.min(axis=0))
    return transform_state(rotated, 0.0, tuple(centre - current))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of ``(x, y, z, w)`` quaternions; ``q2`` rows are rotated by ``q1``."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def transform_state(state: np.ndarray, yaw: float, delta: tuple[float, float]) -> np.ndarray:
    """Rigidly move the whole rope: yaw ``yaw`` [rad] about its own centroid, then
    translate by ``delta`` [m] in the table plane.

    Applied to poses rather than to a point cloud, so the result is a *restorable*
    state: segment orientations are rotated by the same yaw. The rope is not
    re-simulated, so the result is a valid rope shape by construction — it is the
    start rope, moved.
    """
    poses = unpack(state).copy()
    half = 0.5 * float(yaw)
    yaw_quat = np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float64)

    centroid = poses[:, :2].mean(axis=0)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]], dtype=np.float64)
    offset = np.asarray(delta, dtype=np.float64)
    poses[:, :2] = (poses[:, :2] - centroid) @ rot.T + centroid + offset
    poses[:, 3:] = _quat_mul(yaw_quat, poses[:, 3:].astype(np.float64))
    return pack(poses)


def sample_push_action(
    rng: np.random.Generator,
    state: np.ndarray,
    *,
    clearance: float = START_CLEARANCE,
    overshoot: float = PUSH_OVERSHOOT,
    max_tries: int = 1000,
    config: RopeSceneConfig | None = None,
) -> np.ndarray:
    """Sample one random push ``[x_start, y_start, x_end, y_end]`` [m] against ``state``.

    Deliberately *not* uniform over the action box. A uniform sweep does touch
    the rope more often than one might guess — measured at this scale, ~46% of
    uniform sweeps pass within contact distance, because the workspace is only
    0.40 x 0.68 m with a 0.26 m rope near the middle — but that still leaves half
    the dataset as no-ops, and the touches that do land are mostly glancing.
    Aiming guarantees contact *and* a useful drag. Instead:

    1. draw a start point uniformly in the workspace, rejecting any that lands
       within ``clearance`` of the rope (the tool must not start inside it);
    2. pick a rope segment uniformly at random and aim at it;
    3. end the sweep ``overshoot`` past that segment along the same ray, so the
       tool travels *through* the rope rather than stopping at it.

    Pure: it reads only the rope point cloud, so datasets and tests can sample
    actions without a simulator. Falls back to a rope-crossing sweep if no start
    point clears the rope within ``max_tries`` (possible only if the rope fills
    the workspace).
    """
    cloud = positions(state)[:, :2]
    cfg = config or RopeSceneConfig()
    low = np.array([cfg.workspace_x[0], cfg.workspace_y[0]])
    high = np.array([cfg.workspace_x[1], cfg.workspace_y[1]])

    for _ in range(int(max_tries)):
        start = rng.uniform(low, high)
        if np.linalg.norm(cloud - start, axis=1).min() <= clearance:
            continue
        aim = cloud[rng.integers(len(cloud))]
        direction = aim - start
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            continue
        end = aim + (direction / norm) * overshoot
        if np.all(end >= low) and np.all(end <= high):
            return np.concatenate([start, end]).astype(np.float32)

    # Degenerate fallback: sweep the full x-range through the rope's centroid.
    # The centroid is clipped into the box first — the rope can be pushed outside
    # the tool's reach, and an unclipped centroid would make this return an
    # action the caller has to clamp (silently turning it into a different push).
    centre = np.clip(cloud.mean(axis=0), low, high)
    start = np.array([low[0], centre[1]])
    end = np.array([high[0], centre[1]])
    return np.concatenate([start, end]).astype(np.float32)
