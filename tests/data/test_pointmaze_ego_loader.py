"""Egocentric collections: pack a raw train/val pair into LeRobot v3.0 and load it.

Synthetic tensors only; no simulator.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
pytest.importorskip("imageio_ffmpeg")

from jepa_agent.data.envs.point_maze_ego import (  # noqa: E402
    load_point_maze_ego_planning,
    load_point_maze_ego_train_val,
    pack,
)

LENGTHS = {"train": 8, "val": 6}


def manifest(**overrides):
    m = dict(
        view="egocentric",
        action_mode="unicycle",
        maze="u_maze",
        maze_scale=2.0,
        agent_radius=0.25,
        ego_cam_back=0.1,
        ego_fovy=120,
        ego_cam_height=0.3,
        forward_only=False,
        motor_gear=200,
        damping_scale=20,
        density_scale=1,
        lateral_damping=1,
        max_turn=0.3141592653589793,
        heading_alpha=0.2,
        max_speed=10,
        wall_friction=1,
        dynamics_version="ego-driving-v1",
        action_low=[-1, -1],
        action_high=[1, 1],
        wall_style="unique",
        wall_seed=0,
        n_landmarks=4,
        frameskip=5,
        physics_steps_per_env_step=5,
        physics_timestep=0.01,
        coordinate_offset=-0.2,
        state_columns=["x", "y", "vx", "vy", "heading", "cos_heading", "sin_heading"],
        action_columns=["thrust", "turn"],
        render_size=16,
    )
    m.update(overrides)
    return m


def write_collection(root: Path, n: int, offset: float, seed: int, **manifest_overrides):
    (root / "obses").mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    torch.save(torch.arange(n * 7).reshape(1, n, 7).float() + offset, root / "states.pth")
    torch.save(torch.rand(1, n, 10, generator=g) * 2 - 1, root / "actions.pth")
    torch.save(torch.tensor([n]), root / "seq_lengths.pth")
    frames = torch.randint(0, 256, (n, 16, 16, 3), dtype=torch.uint8, generator=g)
    torch.save(frames, root / "obses/episode_000.pth")
    (root / "manifest.json").write_text(json.dumps(manifest(seed=seed, **manifest_overrides)))


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ego")
    write_collection(tmp / "raw/train", LENGTHS["train"], 0, seed=0)
    write_collection(tmp / "raw/val", LENGTHS["val"], 100, seed=42)
    pack(tmp / "raw/train", tmp / "raw/val", tmp / "root")
    return tmp


def test_pack_keeps_each_trajectory_as_its_own_split(packed):
    slices, datasets = load_point_maze_ego_train_val(
        data_path=str(packed / "root"), num_hist=2, num_pred=1
    )
    assert len(slices["train"]) == LENGTHS["train"] - 2
    assert len(slices["valid"]) == LENGTHS["val"] - 2
    for split, folder in (("train", "train"), ("valid", "val")):
        raw = packed / "raw" / folder
        dataset = datasets[split]
        n = LENGTHS[folder]
        assert dataset.seq_lengths.tolist() == [n]
        torch.testing.assert_close(dataset.states, torch.load(raw / "states.pth"))
        torch.testing.assert_close(dataset.actions, torch.load(raw / "actions.pth"))
        torch.testing.assert_close(dataset.proprios, dataset.states)
        frames = torch.load(raw / "obses/episode_000.pth")
        assert torch.equal(dataset._lerobot.frames(0, range(n)), frames)  # lossless
        assert dataset.action_dim == 10
        assert dataset.manifest["seed"] == (0 if folder == "train" else 42)
    assert not (packed / ".root.staging").exists()


def test_planning_exposes_raw_width_without_repacking(packed):
    _, datasets = load_point_maze_ego_planning(
        data_path=str(packed / "root"), frameskip=5, num_hist=1
    )
    for dataset in datasets.values():
        assert dataset.action_dim == 2 and dataset.stored_frameskip == 5
        assert dataset.actions.shape[-1] == 10
        torch.testing.assert_close(dataset.action_mean, torch.zeros(2))
        torch.testing.assert_close(dataset.action_std, torch.ones(2))
        np.testing.assert_array_equal(dataset.action_low, [-1, -1])
        np.testing.assert_array_equal(dataset.action_high, [1, 1])


@pytest.mark.parametrize("frameskip", [0, 3])
def test_planning_rejects_wrong_cadence(packed, frameskip):
    with pytest.raises(ValueError):
        load_point_maze_ego_planning(data_path=str(packed / "root"), frameskip=frameskip)


def test_rejects_normalization_and_env_mismatch(packed):
    root = str(packed / "root")
    with pytest.raises(ValueError, match="raw actions"):
        load_point_maze_ego_train_val(data_path=root, normalize_action=True)
    with pytest.raises(ValueError, match="env maze_scale"):
        load_point_maze_ego_train_val(data_path=root, env_config={"maze_scale": 1})
    load_point_maze_ego_train_val(data_path=root, env_config={"maze_scale": 2.0, "x": None})


@pytest.mark.parametrize(
    "key,value",
    [
        ("maze_scale", 1),
        ("wall_friction", 0.5),
        ("frameskip", 3),
        ("wall_style", "sparse"),
    ],
)
def test_pack_rejects_incompatible_pair(tmp_path, key, value):
    write_collection(tmp_path / "train", 6, 0, seed=0)
    write_collection(tmp_path / "val", 6, 100, seed=42, **{key: value})
    with pytest.raises(ValueError, match="mismatch"):
        pack(tmp_path / "train", tmp_path / "val", tmp_path / "root")


def test_pack_rejects_missing_manifest_and_same_source(tmp_path):
    write_collection(tmp_path / "train", 6, 0, seed=0)
    with pytest.raises(ValueError, match="independent"):
        pack(tmp_path / "train", tmp_path / "train", tmp_path / "root")
    write_collection(tmp_path / "val", 6, 100, seed=42)
    (tmp_path / "val/manifest.json").unlink()
    with pytest.raises(ValueError, match="requires manifest"):
        pack(tmp_path / "train", tmp_path / "val", tmp_path / "root")


def test_loader_rejects_actions_outside_manifest_box(tmp_path):
    write_collection(tmp_path / "train", 6, 0, seed=0)
    write_collection(tmp_path / "val", 6, 100, seed=42)
    torch.save(torch.full((1, 6, 10), -1.5), tmp_path / "train/actions.pth")
    pack(tmp_path / "train", tmp_path / "val", tmp_path / "root")
    with pytest.raises(ValueError, match="violate manifest bounds"):
        load_point_maze_ego_train_val(data_path=str(tmp_path / "root"))


def test_plain_point_maze_root_is_not_an_egocentric_collection(tmp_path):
    from jepa_agent.data.lerobot import convert_frames

    src = tmp_path / "src"
    write_collection(src, 6, 0, seed=0)
    (src / "manifest.json").unlink()
    torch.save(torch.cat([torch.load(src / "states.pth")] * 2), src / "states.pth")
    torch.save(torch.cat([torch.load(src / "actions.pth")] * 2), src / "actions.pth")
    torch.save(torch.tensor([6, 6]), src / "seq_lengths.pth")
    (src / "obses/episode_001.pth").symlink_to(src / "obses/episode_000.pth")
    convert_frames(src, tmp_path / "root", splits={"train": [0], "val": [1]})
    with pytest.raises(ValueError, match="not an egocentric collection"):
        load_point_maze_ego_train_val(data_path=str(tmp_path / "root"))


def test_pack_refuses_an_output_holding_its_sources_and_keeps_existing_roots(tmp_path):
    write_collection(tmp_path / "ego/train", 6, 0, seed=0)
    write_collection(tmp_path / "ego/val", 6, 100, seed=42)
    with pytest.raises(ValueError, match="its own source"):
        pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "ego", overwrite=True)
    assert (tmp_path / "ego/train/states.pth").exists()
    pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root")
    with pytest.raises(FileExistsError):
        pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root")
    pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root", overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ego", "root"]
