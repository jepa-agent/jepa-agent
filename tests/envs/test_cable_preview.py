"""CPU contracts for the native-cable preview, with no Isaac Lab runtime."""

import numpy as np
import pytest

from jepa_agent.envs.isaaclab.cable_preview.contract import (
    FORMAT,
    make_outgoing,
    sample_push,
    validate_trajectory,
)


def test_outgoing_keeps_actions_and_adds_only_terminal_zero():
    actions = np.arange(8, dtype=np.float32).reshape(2, 4)
    result = make_outgoing(actions)
    np.testing.assert_array_equal(result[:-1], actions)
    assert result.shape == (3, 4)
    assert not result[-1].any()


@pytest.mark.parametrize("seed", range(20))
def test_sampler_clears_all_segments_and_crosses_rope(seed):
    points = np.column_stack([np.linspace(0.39, 0.65, 12), np.zeros(12), np.full(12, 0.005)])
    action = sample_push(np.random.default_rng(seed), points).reshape(2, 2)
    assert np.all(action > [0.31, -0.30]) and np.all(action < [0.75, 0.30])
    # The unbent rope lies on y=0, so the sweep must straddle that line.
    assert action[0, 1] * action[1, 1] < 0
    assert np.linalg.norm(action[1] - action[0]) > 0.06


@pytest.mark.parametrize(
    "points", [np.zeros((3, 3)), np.full((12, 3), np.nan), np.full((12, 3), 10)]
)
def test_sampler_rejects_invalid_or_unreachable_geometry(points):
    with pytest.raises(ValueError):
        sample_push(np.random.default_rng(0), points)


@pytest.fixture
def trajectory():
    states = np.zeros((3, 174), dtype=np.float32)
    states[:, :84].reshape(3, 12, 7)[:, :, 6] = 1
    return dict(
        frames=np.zeros((3, 224, 224, 3), dtype=np.uint8),
        actions=np.zeros((3, 4), dtype=np.float32),
        states=states,
        proprio=states[:, -18:].copy(),
        timestamps_s=np.array([0.0, 1.0, 2.0]),
    )


def test_aligned_trajectory(trajectory):
    trajectory["actions"][:2] = [0.4, -0.1, 0.5, 0.1]
    validate_trajectory(trajectory)


@pytest.mark.parametrize("case", ["tail", "infinity", "length", "time", "proprio", "quaternion"])
def test_bad_trajectory_is_rejected(trajectory, case):
    trajectory["actions"][:2] = [0.4, -0.1, 0.5, 0.1]
    if case == "tail":
        trajectory["actions"][-1] = 1
    elif case == "infinity":
        trajectory["states"][0, 0] = np.inf
    elif case == "length":
        trajectory["frames"] = trajectory["frames"][:-1]
    elif case == "time":
        trajectory["timestamps_s"][1] = 0
    elif case == "proprio":
        trajectory["proprio"][0, 0] = 1
    else:
        trajectory["states"][0, 3:7] = 0
    with pytest.raises(ValueError):
        validate_trajectory(trajectory)


def test_cli_help_needs_no_simulator():
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "jepa_agent.envs.isaaclab.cable_preview.collect", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    assert "--episodes" in result.stdout


def test_bad_manifest_cannot_write_outside_collection(tmp_path):
    import json

    from jepa_agent.envs.isaaclab.cable_preview.validate import validate_batch

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": FORMAT,
                "camera": "fixed_scene",
                "episodes": [{"id": "../elsewhere", "pushes": 2}],
            }
        )
    )
    with pytest.raises(ValueError, match="episode"):
        validate_batch(tmp_path)
    assert not (tmp_path / "qa.json").exists()


def test_json_write_does_not_follow_existing_temporary_symlink(tmp_path):
    from jepa_agent.envs.isaaclab.cable_preview.contract import write_json

    outside = tmp_path / "private"
    outside.write_text("preserve")
    data = tmp_path / "data"
    data.mkdir()
    (data / "qa.json.tmp").symlink_to(outside)
    write_json(data / "qa.json", {"ok": True})
    assert outside.read_text() == "preserve"


def test_drag_uses_documented_linear_and_angular_rates():
    wp = pytest.importorskip("warp")
    from jepa_agent.envs.isaaclab.cable_preview.drag import cable_drag

    wp.init()
    ids = wp.array([0], dtype=int, device="cpu")
    pose = wp.array([[0, 0, 0, 0, 0, 0, 1]], dtype=wp.transform, device="cpu")
    velocity = wp.array([[1, 0, 0, 0, 2, 0]], dtype=wp.spatial_vectorf, device="cpu")
    mass = wp.array([2.0], dtype=float, device="cpu")
    inertia = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
    forces = wp.zeros(1, dtype=wp.spatial_vectorf, device="cpu")
    wp.launch(cable_drag, dim=1, inputs=[ids, pose, velocity, mass, inertia, forces], device="cpu")
    np.testing.assert_allclose(forces.numpy(), [[-40, 0, 0, 0, -400, 0]])


@pytest.fixture
def batch(tmp_path, trajectory, monkeypatch):
    import json

    Image = pytest.importorskip("PIL.Image")
    from jepa_agent.envs.isaaclab.cable_preview import validate

    trajectory["actions"][:2] = [0.4, -0.1, 0.5, 0.1]
    episode = tmp_path / "episodes" / "000"
    episode.mkdir(parents=True)
    np.savez_compressed(episode / "trajectory.npz", **trajectory)
    for name in ["initial.png", "final.png", "frame_00.png", "frame_01.png", "frame_02.png"]:
        Image.fromarray(trajectory["frames"][0]).save(episode / name)
    entry = dict(
        id=0,
        seed=42,
        pushes=2,
        rows=3,
        contacts=0,
        video_frames=3,
        duration_s=2.0,
        mean_motion_mm=0.0,
        metrics=[
            dict(
                push=i,
                collision_detected=False,
                chamfer_m=0.0,
                home_tip_error_m=0.0,
                end_time_s=float(i),
            )
            for i in [1, 2]
        ],
    )
    manifest = dict(
        format=FORMAT,
        camera="fixed_scene",
        episodes=[entry],
        idle_drift_m_over_5s=[0.0],
        limitations=[],
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "scene_config.json").write_text("{}")
    (episode / "metadata.json").write_text(json.dumps(entry))
    (episode / "rollout.mp4").write_bytes(b"external decoder mocked at subprocess boundary")
    monkeypatch.setattr(
        validate.subprocess,
        "check_output",
        lambda args: json.dumps(
            {
                "streams": [dict(width=224, height=224, nb_read_frames="3")],
            }
        ).encode(),
    )
    return tmp_path, manifest, entry


def test_batch_export_preserves_temporary_symlink_targets(batch):
    import json
    import zipfile

    from jepa_agent.envs.isaaclab.cable_preview.validate import validate_batch

    tmp_path, manifest, entry = batch
    outside = tmp_path / "preserve"
    outside.write_text("private")
    for name in ["qa.json.tmp", "checksums.json.tmp", "trajectories.zip.tmp"]:
        (tmp_path / name).symlink_to(outside)
    qa = validate_batch(tmp_path)
    assert qa["episodes"] == 1 and qa["pushes"] == 2 and qa["observations"] == 3
    assert qa["identical_adjacent_frames"] == 2  # Valid stationary transitions are retained.
    assert outside.read_text() == "private"
    with zipfile.ZipFile(tmp_path / "trajectories.zip") as archive:
        assert "episodes/000/trajectory.npz" in archive.namelist()
    manifest["episodes"] = [{**entry, "rows": "<img src=x onerror=alert(1)>"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="row count"):
        validate_batch(tmp_path)


@pytest.mark.parametrize("filename", ["initial.png", "final.png", "frame_01.png"])
@pytest.mark.parametrize("corrupt", [False, True], ids=["mismatched", "corrupt"])
def test_batch_rejects_wrong_boundary_images(batch, filename, corrupt):
    from PIL import Image

    from jepa_agent.envs.isaaclab.cable_preview.validate import validate_batch

    root, _, _ = batch
    image = root / "episodes" / "000" / filename
    if corrupt:
        image.write_bytes(b"not a PNG")
    else:
        Image.fromarray(np.ones((224, 224, 3), dtype=np.uint8)).save(image)
    with pytest.raises(ValueError, match="image"):
        validate_batch(root)
    assert not (root / "qa.json").exists()


@pytest.mark.parametrize("field", ["seed", "metrics"])
def test_batch_rejects_contradictory_episode_metadata(batch, field):
    import json

    from jepa_agent.envs.isaaclab.cable_preview.validate import validate_batch

    root, _, entry = batch
    entry[field] = 999 if field == "seed" else []
    (root / "episodes" / "000" / "metadata.json").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="metadata"):
        validate_batch(root)
    assert not (root / "qa.json").exists()


def test_provenance_tracks_sampler_and_drag_changes(tmp_path, monkeypatch):
    import hashlib

    from jepa_agent.envs.isaaclab.cable_preview import contract

    for name in ["collect.py", "contract.py", "drag.py"]:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(contract, "__file__", str(tmp_path / "contract.py"))
    before = contract.source_hashes()
    for name in ["contract", "drag"]:
        (tmp_path / f"{name}.py").write_text("changed")
        after = contract.source_hashes()
        assert after[name] != before[name]
        assert after[name] == hashlib.sha256(b"changed").hexdigest()
        assert after["collector"] == before["collector"]


@pytest.mark.parametrize("case", ["overhead", "two_panel_video"])
def test_batch_rejects_other_camera_contracts(batch, monkeypatch, case):
    import json

    from jepa_agent.envs.isaaclab.cable_preview import validate

    root, manifest, _ = batch
    if case == "overhead":
        manifest["camera"] = "overhead"
        (root / "manifest.json").write_text(json.dumps(manifest))
    else:
        monkeypatch.setattr(
            validate.subprocess,
            "check_output",
            lambda args: json.dumps(
                {
                    "streams": [dict(width=672, height=366, nb_read_frames="3")],
                }
            ).encode(),
        )
    with pytest.raises(ValueError, match=r"camera|video"):
        validate.validate_batch(root)
