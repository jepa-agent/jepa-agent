"""Synthetic tensor loader tests: no simulator or rendered data."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from jepa_agent.data.envs.point_maze_ego import (  # noqa: E402
    load_point_maze_ego_planning,
    load_point_maze_ego_train_val,
)


@pytest.fixture
def collections(tmp_path):
    paths = {}
    for split, offset in (("train", 0), ("valid", 100)):
        root = tmp_path / split
        (root / "obses").mkdir(parents=True)
        torch.save(torch.arange(42).reshape(1, 6, 7).float() + offset, root / "states.pth")
        torch.save(torch.arange(60).reshape(1, 6, 10).float() / 60, root / "actions.pth")
        torch.save(torch.tensor([6]), root / "seq_lengths.pth")
        torch.save(torch.zeros(6, 2, 2, 3, dtype=torch.uint8), root / "obses/episode_000.pth")
        manifest = dict(
            view="egocentric",
            action_mode="unicycle",
            maze="u_maze",
            maze_scale=2.0,
            agent_radius=0.25,
            ego_cam_back=0.1,
            ego_fovy=120,
            ego_cam_height=0.3,
            forward_only=True,
            motor_gear=200,
            damping_scale=20,
            density_scale=1,
            lateral_damping=1,
            max_turn=0.15707963267948966,
            heading_alpha=0.2,
            max_speed=10,
            wall_friction=1,
            dynamics_version="ego-driving-v1",
            action_low=[0, -1],
            action_high=[1, 1],
            wall_style="sparse",
            wall_seed=0,
            n_landmarks=4,
            frameskip=5,
            physics_steps_per_env_step=5,
            physics_timestep=0.01,
            coordinate_offset=-0.2,
            state_columns=["x", "y", "vx", "vy", "heading", "cos_heading", "sin_heading"],
            action_columns=["thrust", "turn"],
            render_size=2,
        )
        (root / "manifest.json").write_text(json.dumps(manifest))
        paths["data_path" if split == "train" else "valid_data_path"] = str(root)
    return paths


def test_independent_splits_and_packed_training_actions(collections):
    slices, datasets = load_point_maze_ego_train_val(**collections, num_hist=2, num_pred=1)
    assert len(slices["train"]) == len(slices["valid"]) == 4
    train, valid = datasets["train"], datasets["valid"]
    torch.testing.assert_close(valid.states, train.states + 100)
    assert train.action_dim == valid.action_dim == 10
    assert slices["train"].action_dim == 10
    torch.testing.assert_close(train.proprios, train.states)
    train.load_visual_frames(0, [1, 3])
    cached = train._episode_cache[0]
    train.load_visual_frames(0, [2])
    assert train._episode_cache[0] is cached


def test_planning_exposes_raw_width_without_repacking(collections):
    _, datasets = load_point_maze_ego_planning(**collections, frameskip=5, num_hist=1)
    for dataset in datasets.values():
        assert dataset.action_dim == 2 and dataset.stored_frameskip == 5
        assert dataset.actions.shape == (1, 6, 10)
        torch.testing.assert_close(dataset.action_mean, torch.zeros(2))
        torch.testing.assert_close(dataset.action_std, torch.ones(2))


@pytest.mark.parametrize("frameskip", [0, 3])
def test_planning_rejects_wrong_cadence(collections, frameskip):
    with pytest.raises(ValueError):
        load_point_maze_ego_planning(**collections, frameskip=frameskip)


def test_rejects_same_split_and_normalization(collections):
    with pytest.raises(ValueError, match="independent"):
        load_point_maze_ego_train_val(
            data_path=collections["data_path"], valid_data_path=collections["data_path"]
        )
    with pytest.raises(ValueError, match="raw actions"):
        load_point_maze_ego_train_val(**collections, normalize_action=True)


@pytest.mark.parametrize(
    "key,value",
    [
        ("maze_scale", 1),
        ("wall_friction", 0.5),
        ("dynamics_version", "unknown"),
        ("action_low", [-1, -1]),
        ("frameskip", 3),
        ("action_columns", ["turn", "thrust"]),
    ],
)
def test_manifest_mismatch_rejected(collections, key, value):
    path = Path(collections["valid_data_path"]) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_point_maze_ego_planning(**collections)


def test_environment_mismatch_and_missing_manifest(collections):
    with pytest.raises(ValueError, match="env maze_scale"):
        load_point_maze_ego_train_val(**collections, env_config={"maze_scale": 1})
    (Path(collections["data_path"]) / "manifest.json").unlink()
    with pytest.raises(ValueError, match="requires manifest"):
        load_point_maze_ego_train_val(**collections)


def test_loader_rejects_actions_outside_manifest_box(collections):
    root = Path(collections["data_path"])
    torch.save(torch.full((1, 6, 10), -1.0), root / "actions.pth")
    with pytest.raises(ValueError, match="violate manifest bounds"):
        load_point_maze_ego_train_val(**collections)


@pytest.mark.parametrize("forward_only", [False, True])
def test_manifest_bounds_reach_action_space(collections, forward_only):
    import numpy as np

    from jepa_agent.agents.action_space import ActionSpaceSpec

    low = [0 if forward_only else -1, -1]
    for path in collections.values():
        manifest_path = Path(path) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(forward_only=forward_only, action_low=low)
        manifest_path.write_text(json.dumps(manifest))
    _, datasets = load_point_maze_ego_planning(**collections, frameskip=5, num_hist=1)
    for dataset in datasets.values():
        spec = ActionSpaceSpec(
            5,
            dataset.action_dim,
            np.asarray(dataset.action_mean),
            np.asarray(dataset.action_std),
            dataset.action_low,
            dataset.action_high,
        )
        projected = spec.project(torch.full((1, 2, 10), -2.0))
        np.testing.assert_array_equal(spec.to_env(projected)[0], np.tile(low, (10, 1)))
