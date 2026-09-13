# Rope state layout, Chamfer metric, goal transform and push-action sampler,
# ported from DINO-WM's env/deformable_env (https://dino-wm.github.io/, MIT).
"""Rope state vectors, goal sampling, and the success criterion — pure numpy.

Nothing here imports Newton or Warp: :meth:`RopeAgentEnv.evaluate` must score
stored states without booting a simulator (see :mod:`jepa_agent.envs.core`), and
the dataset/reward paths score offline.

State layout mirrors what the simulator actually needs to be restored: the pose
of every rod segment body, ``(n_segments, 7)`` as ``(px, py, pz, qx, qy, qz, qw)``,
flattened. The success criterion reads only the positions, matching DINO-WM's
``FlexEnvWrapper.eval_state``, which slices ``[:, :3]`` off its ``(N, 4)`` PyFlex
particle array before computing Chamfer distance.
"""

from __future__ import annotations

import numpy as np

from jepa_agent.envs.rope.config import (
    PUSH_OVERSHOOT,
    START_CLEARANCE,
    WORKSPACE_X,
    WORKSPACE_Y,
)

STATE_STRIDE = 7
"""Per-segment state entries: 3 position + 4 quaternion (x, y, z, w)."""

SUCCESS_CHAMFER_M = 0.02
"""Success threshold on the symmetric Chamfer distance [m]; see docs/envs/rope.md.

DINO-WM ships ``success_threshold = 0`` for the deformable envs, i.e. success is
never declared and only the distance is reported. A criterion that can never
fire is useless to a planner, so this port picks a real one: 2 cm, about three
rope radii and 5% of the rope length, which is the scale at which two rope
configurations read as the same shape in the 224x224 frame.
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

    Mean nearest-neighbour distance in both directions, summed — the same
    definition as DINO-WM's ``chamfer_distance`` (``dis_xy + dis_yx``), so
    numbers are comparable to the upstream rope task up to the unit change
    (PyFlex units -> metres).
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.size == 0 or b.size == 0:
        raise ValueError("chamfer_distance needs two non-empty point clouds")
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(dist.min(axis=1).mean() + dist.min(axis=0).mean())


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

    This is DINO-WM's ``transfer_state`` for the rope (rotation about the up axis
    plus an in-plane offset, scale fixed at 1), lifted to poses so the result is
    a *restorable* state and not just a point cloud: segment orientations are
    rotated by the same yaw. The rope is not re-simulated, so the result is a
    valid rope shape by construction — it is the start rope, moved.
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
) -> np.ndarray:
    """Sample one random push ``[x_start, y_start, x_end, y_end]`` [m] against ``state``.

    A port of DINO-WM's ``flex_env.sample_deform_actions``, which is deliberately
    *not* uniform in the action box: a uniformly random sweep across a 0.35 x 0.50 m
    table almost never touches a 0.4 m rope, and the resulting dataset would be
    mostly no-ops. Instead:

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
    low = np.array([WORKSPACE_X[0], WORKSPACE_Y[0]])
    high = np.array([WORKSPACE_X[1], WORKSPACE_Y[1]])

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
