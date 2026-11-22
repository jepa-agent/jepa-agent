"""Pure NumPy push sampling and the fixed native-cable preview schema."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

FORMAT = "isaaclab-rope-preview-v2"


def make_outgoing(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if (
        actions.ndim != 2
        or actions.shape[1] != 4
        or not len(actions)
        or not np.isfinite(actions).all()
    ):
        raise ValueError("actions must be finite (pushes, 4) with at least one push")
    return np.concatenate([actions, np.zeros((1, 4), dtype=np.float32)])


def sample_push(rng, points):
    points = np.asarray(points)
    if points.shape != (12, 3) or not np.isfinite(points).all():
        raise ValueError("nonfinite rope")
    segments = points[1:, :2] - points[:-1, :2]
    for _ in range(1000):
        target = points[int(rng.integers(2, len(points) - 2)), :2]
        angle = rng.uniform(0, 2 * np.pi)
        if np.linalg.norm(points[:, :2].mean(0) - [0.52, 0]) > 0.08:
            angle = np.arctan2(-target[1], 0.52 - target[0]) + rng.uniform(-0.6, 0.6)
        direction = np.array([np.cos(angle), np.sin(angle)])
        start = target - rng.uniform(0.035, 0.055) * direction
        end = target + rng.uniform(0.025, 0.045) * direction
        pair = np.stack([start, end])
        if (pair <= [0.31, -0.30]).any() or (pair >= [0.75, 0.30]).any():
            continue
        t = np.clip(
            np.sum((start - points[:-1, :2]) * segments, axis=1)
            / (np.sum(segments**2, axis=1) + 1e-12),
            0,
            1,
        )
        distances = np.linalg.norm(start - (points[:-1, :2] + t[:, None] * segments), axis=1)
        if distances.min() > 0.025:
            return pair.reshape(4).astype(np.float32)
    raise ValueError("no reachable push with clear start after 1000 samples")


def source_hashes() -> dict[str, str]:
    """Fingerprint every module that controls generation or applied forces."""
    return {
        key: hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
        for key, filename in [
            ("collector", "collect.py"),
            ("contract", "contract.py"),
            ("drag", "drag.py"),
        ]
    }


def write_json(path: Path, value: dict) -> None:
    """Readers see either the old JSON or the completed replacement."""
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, default=str)
            f.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_trajectory(arrays) -> None:
    """Reject mismatched rows, invalid state or a non-outgoing action boundary."""
    t = len(arrays["states"])
    shapes = {
        "frames": (t, 224, 224, 3),
        "states": (t, 174),
        "actions": (t, 4),
        "proprio": (t, 18),
        "timestamps_s": (t,),
    }
    if t < 2:
        raise ValueError("an episode needs an initial row and at least one push")
    for name, shape in shapes.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name}: expected finite {shape}, got {arrays[name].shape}")
    if arrays["frames"].dtype != np.uint8:
        raise ValueError("frames must be uint8 RGB")
    actions = arrays["actions"]
    if np.any(actions[-1]):
        raise ValueError("last outgoing action must be zero")
    endpoints = actions[:-1].reshape(-1, 2)
    if np.any(endpoints <= [0.31, -0.30]) or np.any(endpoints >= [0.75, 0.30]):
        raise ValueError("applied actions must be inside the calibrated workspace")
    times = arrays["timestamps_s"]
    if times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must start at zero and increase strictly")
    if not np.array_equal(arrays["proprio"], arrays["states"][:, -18:]):
        raise ValueError("proprio must be the recorded robot joint positions/velocities")
    quaternions = arrays["states"][:, :84].reshape(t, 12, 7)[:, :, 3:]
    if not np.allclose(np.linalg.norm(quaternions, axis=-1), 1, atol=0.002):
        raise ValueError("segment quaternions must be normalized xyzw")
