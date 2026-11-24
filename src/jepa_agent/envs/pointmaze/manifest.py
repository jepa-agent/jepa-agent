"""Versioned egocentric geometry, dynamics, and action contract."""

import json
from pathlib import Path

import numpy as np

CONTRACT_KEYS = (
    "view",
    "action_mode",
    "maze_scale",
    "agent_radius",
    "ego_cam_back",
    "ego_fovy",
    "ego_cam_height",
    "forward_only",
    "motor_gear",
    "damping_scale",
    "density_scale",
    "lateral_damping",
    "max_turn",
    "heading_alpha",
    "max_speed",
    "wall_friction",
    "dynamics_version",
    "action_low",
    "action_high",
    "wall_style",
    "wall_seed",
    "n_landmarks",
)
DATA_KEYS = (
    "maze",
    "frameskip",
    "physics_steps_per_env_step",
    "physics_timestep",
    "coordinate_offset",
    "state_columns",
    "action_columns",
    "render_size",
)


def read_manifest(path):
    """Read and validate a raw collection's ``manifest.json``."""
    path = Path(path) / "manifest.json"
    if not path.exists():
        raise ValueError(f"egocentric collection requires manifest: {path}")
    return validate_fields(json.loads(path.read_text()))


def validate_fields(manifest):
    """Check a collector manifest's contract fields; return it unchanged."""
    missing = [key for key in (*CONTRACT_KEYS, *DATA_KEYS) if key not in manifest]
    if missing:
        raise ValueError(f"manifest missing contract fields: {missing}")
    if manifest["view"] != "egocentric":
        raise ValueError("manifest view must be egocentric")
    if manifest["dynamics_version"] not in ("ego-driving-v1", "pointmaze-v1"):
        raise ValueError("unsupported dynamics_version")
    if manifest["action_mode"] not in ("world", "unicycle"):
        raise ValueError("unknown manifest action_mode")
    expected_version = "ego-driving-v1" if manifest["action_mode"] == "unicycle" else "pointmaze-v1"
    if manifest["dynamics_version"] != expected_version:
        raise ValueError("manifest dynamics_version disagrees with action_mode")
    if not isinstance(manifest["forward_only"], bool):
        raise ValueError("manifest forward_only must be boolean")
    if manifest["forward_only"] and manifest["action_mode"] != "unicycle":
        raise ValueError("manifest forward_only requires unicycle")
    for key in ("maze_scale", "agent_radius", "motor_gear", "density_scale", "ego_cam_height"):
        if not np.isfinite(manifest[key]) or manifest[key] <= 0:
            raise ValueError(f"manifest {key} must be positive and finite")
    for key in ("damping_scale", "max_turn", "lateral_damping"):
        if not np.isfinite(manifest[key]) or manifest[key] < 0:
            raise ValueError(f"manifest {key} must be nonnegative and finite")
    for key in ("wall_friction", "max_speed"):
        value = manifest[key]
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"manifest {key} must be nonnegative and finite")
    if (
        not isinstance(manifest["frameskip"], int)
        or manifest["frameskip"] < 1
        or manifest["coordinate_offset"] != -0.2
        or manifest["physics_steps_per_env_step"] != 5
        or manifest["physics_timestep"] != 0.01
    ):
        raise ValueError("manifest coordinate offset or cadence is invalid")
    tail = (
        ["heading", "cos_heading", "sin_heading"]
        if manifest["action_mode"] == "unicycle"
        else ["heading", "heading_ema_vx", "heading_ema_vy"]
    )
    if manifest["state_columns"] != ["x", "y", "vx", "vy", *tail]:
        raise ValueError("manifest state_columns mismatch")
    low, high = (np.asarray(manifest[key], dtype=float) for key in ("action_low", "action_high"))
    if (
        low.shape != (2,)
        or high.shape != (2,)
        or not np.isfinite([low, high]).all()
        or np.any(low >= high)
    ):
        raise ValueError("manifest action bounds must be finite ordered 2-D vectors")
    expected_low = [0, -1] if manifest["forward_only"] else [-1, -1]
    if not np.array_equal(low, expected_low) or not np.array_equal(high, [1, 1]):
        raise ValueError("manifest action bounds disagree with forward_only")
    columns = (
        ["thrust", "turn"] if manifest["action_mode"] == "unicycle" else ["force_x", "force_y"]
    )
    if manifest["action_columns"] != columns:
        raise ValueError("manifest action_columns mismatch")
    return manifest


def validate_compatible(first, second, keys=CONTRACT_KEYS + DATA_KEYS):
    for key in keys:
        if first[key] != second[key]:
            raise ValueError(
                f"egocentric manifest mismatch for {key}: {first[key]!r} != {second[key]!r}"
            )


def validate_environment(manifest, env):
    actual = {key: getattr(env, key) for key in CONTRACT_KEYS}
    actual["action_low"] = env.action_low.tolist()
    actual["action_high"] = env.action_high.tolist()
    validate_compatible(manifest, actual, CONTRACT_KEYS)
    from jepa_agent.envs.pointmaze.env import MAZE_SPECS

    if MAZE_SPECS.get(manifest["maze"], manifest["maze"]) != env.str_maze_spec:
        raise ValueError("egocentric manifest maze mismatch")
    if (
        manifest["physics_steps_per_env_step"] != env.frame_skip
        or manifest["physics_timestep"] != env.model.opt.timestep
    ):
        raise ValueError("egocentric manifest physics cadence mismatch")
