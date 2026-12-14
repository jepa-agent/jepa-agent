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

from jepa_agent.data.envs.point_maze_ego.loader import (  # noqa: E402
    load_point_maze_ego_planning,
    load_point_maze_ego_train_val,
    pack,
)

LENGTHS = {"train": 8, "val": 6}


def manifest(**overrides):
    m = dict(
        view="egocentric",
        success_radius=1.0,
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
        assert torch.equal(dataset.readers[0].frames(0, range(n)), frames)  # lossless
        assert dataset.readers[0].sidecar["parent"] == "root"
        assert dataset.action_dim == 10
        assert dataset.manifest["seed"] == (0 if folder == "train" else 42)
    assert (packed / "root/README.md").read_text().startswith("# root\n")
    assert not list(packed.glob(".root.pack-*"))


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


def test_action_statistics_refuse_a_constant_column():
    from types import SimpleNamespace

    from jepa_agent.data.envs.point_maze_ego.loader import _train_stats

    actions = torch.rand(1, 6, 2)
    actions[..., 1] = 0.5  # the turn never changes
    dataset = SimpleNamespace(seq_lengths=[6], actions=actions, action_dim=2)
    with pytest.raises(ValueError, match="both action columns to vary"):
        _train_stats(dataset)  # type: ignore[arg-type]


def test_normalizes_both_splits_with_the_training_trajectory(packed):
    root = str(packed / "root")
    _, raw = load_point_maze_ego_train_val(data_path=root)
    _, norm = load_point_maze_ego_train_val(data_path=root, normalize_action=True)
    moves = raw["train"].actions[0].reshape(-1, 2)
    mean, std = moves.mean(dim=0), moves.std(dim=0)
    for split in ("train", "valid"):
        torch.testing.assert_close(norm[split].action_mean, mean.repeat(5))
        torch.testing.assert_close(norm[split].action_std, std.repeat(5))
        torch.testing.assert_close(
            norm[split].actions, (raw[split].actions - mean.repeat(5)) / std.repeat(5)
        )
        torch.testing.assert_close(norm[split].states, raw[split].states)  # states stay raw
        torch.testing.assert_close(norm[split].proprio_mean, raw["train"].states[0].mean(dim=0))
    with pytest.raises(ValueError, match="stats_from"):
        load_point_maze_ego_train_val(data_path=root, normalize_action=True, stats_from="train_val")


def test_a_checkpoints_statistics_replace_the_loaders(packed):
    from jepa_agent.data.stats import stats_of

    root = str(packed / "root")
    _, norm = load_point_maze_ego_train_val(data_path=root, normalize_action=True)
    saved = stats_of(norm["train"])
    # a raw config adopts a normalized checkpoint's statistics, and planning reduces them
    _, adopted = load_point_maze_ego_train_val(data_path=root, norm_stats=saved)
    torch.testing.assert_close(adopted["valid"].actions, norm["valid"].actions)
    _, plan = load_point_maze_ego_planning(data_path=root, frameskip=5, norm_stats=saved)
    for dataset in plan.values():
        assert dataset.action_dim == 2
        torch.testing.assert_close(dataset.action_mean, saved["action_mean"][:2])
        torch.testing.assert_close(dataset.action_std, saved["action_std"][:2])
        torch.testing.assert_close(
            dataset.actions, norm["valid" if dataset is plan["valid"] else "train"].actions
        )
    # a checkpoint that trained raw keeps the data raw even when the config normalizes
    _, raw = load_point_maze_ego_train_val(data_path=root)
    _, kept = load_point_maze_ego_train_val(
        data_path=root, normalize_action=True, norm_stats=stats_of(raw["train"])
    )
    torch.testing.assert_close(kept["train"].actions, raw["train"].actions)


def test_rejects_env_mismatch(packed):
    root = str(packed / "root")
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
    with pytest.raises(ValueError, match="source"):
        pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "ego/train/nested")
    assert (tmp_path / "ego/train/states.pth").exists()
    pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root")
    with pytest.raises(FileExistsError):
        pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root")
    pack(tmp_path / "ego/train", tmp_path / "ego/val", tmp_path / "root", overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ego", "root"]


def test_loader_compares_only_contract_fields_and_normalizes_maze(packed):
    from jepa_agent.envs.pointmaze.env import MAZE_SPECS

    load_point_maze_ego_train_val(
        data_path=str(packed / "root"),
        env_config={"maze": MAZE_SPECS["u_maze"], "success_radius": 0.5, "seed": 123},
    )
    with pytest.raises(ValueError, match="env maze"):
        load_point_maze_ego_train_val(data_path=str(packed / "root"), env_config={"maze": "medium"})


def test_pack_conversion_failure_preserves_existing_output(tmp_path, monkeypatch):
    import jepa_agent.data.envs.point_maze_ego.loader as module

    write_collection(tmp_path / "train", 6, 0, seed=0)
    write_collection(tmp_path / "val", 6, 100, seed=42)
    out = tmp_path / "root"
    out.mkdir()
    (out / "sentinel").write_bytes(b"existing dataset")

    def fail_conversion(src, dst, **kwargs):
        assert dst.name == out.name
        assert (out / "sentinel").read_bytes() == b"existing dataset"
        dst.mkdir(parents=True)
        (dst / "partial").touch()
        raise RuntimeError("injected conversion failure")

    monkeypatch.setattr(module, "convert_frames", fail_conversion)
    with pytest.raises(RuntimeError, match="injected"):
        pack(tmp_path / "train", tmp_path / "val", out, overwrite=True)
    assert (out / "sentinel").read_bytes() == b"existing dataset"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["root", "train", "val"]
    assert (tmp_path / "train/states.pth").exists()
    assert (tmp_path / "val/states.pth").exists()


@pytest.mark.parametrize("failure", ["backup", "publication"])
def test_pack_publication_failure_restores_output_and_retains_replacement(
    tmp_path, monkeypatch, failure
):
    import jepa_agent.data.envs.point_maze_ego.loader as module

    write_collection(tmp_path / "train", 6, 0, seed=0)
    write_collection(tmp_path / "val", 6, 100, seed=42)
    out = tmp_path / "root"
    out.mkdir()
    (out / "sentinel").write_text("old")

    def convert(src, dst, **kwargs):
        dst.mkdir(parents=True)
        (dst / "sentinel").write_text("new")
        return {}

    rename = Path.rename

    def fail_publish(path, target):
        if (failure == "publication" and path.parent.name == "building") or (
            failure == "backup" and path == out
        ):
            raise OSError("injected rename failure")
        return rename(path, target)

    monkeypatch.setattr(module, "convert_frames", convert)
    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="injected"):
        pack(tmp_path / "train", tmp_path / "val", out, overwrite=True)
    assert (out / "sentinel").read_text() == "old"
    (workspace,) = tmp_path.glob(".root.pack-*")
    assert (workspace / "building/root/sentinel").read_text() == "new"
    assert not (workspace / "staging").exists()


def test_the_loader_reads_frame_caches(packed):
    from jepa_agent.data.frame_cache import write_frame_cache
    from jepa_agent.data.lerobot import LeRobotV3Reader

    root = packed / "root"
    for folder in ("train", "val"):
        write_frame_cache(LeRobotV3Reader(root / folder))
    _, decoded = load_point_maze_ego_train_val(data_path=str(root))
    _, cached = load_point_maze_ego_train_val(data_path=str(root), frame_cache=True)
    for split in ("train", "valid"):
        assert all(r.frame_cache is not None for r in cached[split].readers)
        n = LENGTHS["train" if split == "train" else "val"]
        torch.testing.assert_close(
            cached[split].load_visual_frames(0, range(n)),
            decoded[split].load_visual_frames(0, range(n)),
        )


class _MeanTokens:
    """A frozen part's stand-in: each frame's channel means, one token per frame."""

    def to(self, device):
        return self

    def eval(self):
        return self

    def cache_identity(self):
        return {"name": "mean"}

    def frozen_features(self, x):
        return x.mean(dim=(-2, -1))[..., None, :]  # (b, t, 1, 3)


def test_the_loader_reads_feature_caches_of_one_long_trajectory(packed, tmp_path):
    """A split is one trajectory, so its feature cache is built in chunks that span shards
    (episodes are not kept whole), and the loader reads it alone or beside frames."""
    import shutil

    from jepa_agent.data.feature_cache import FeatureCache, feature_cache_dir, write_feature_cache
    from jepa_agent.data.frame_cache import write_frame_cache

    root = tmp_path / "root"
    shutil.copytree(packed / "root", root)
    _, decoded = load_point_maze_ego_train_val(data_path=str(root))
    for dset in decoded.values():
        reader = dset.readers[0]
        write_frame_cache(reader, overwrite=True)  # the copy may hold one already
        write_feature_cache(
            dset,
            reader,
            _MeanTokens(),
            feature_cache_dir(reader.root, "mean"),
            meta={},
            device="cpu",
            num_workers=0,
            batch_frames=3,
            shard_bytes=5 * 3 * 2,  # five float16 (1, 3) rows
        )
        cache = FeatureCache.open(
            reader.root, "mean", reader.valid_counts, reader.episode_fingerprint()
        )
        assert len(cache.meta["shards"]) == -(-reader.valid_counts[0] // 5) > 1
    _, features = load_point_maze_ego_train_val(data_path=str(root), frozen_features="mean")
    _, both = load_point_maze_ego_train_val(
        data_path=str(root), frozen_features="mean", frame_cache=True
    )
    for split in ("train", "valid"):
        n = LENGTHS["train" if split == "train" else "val"]
        frames = decoded[split].load_visual_frames(0, range(n))
        obs = features[split][0][0]
        assert set(obs) == {"frozen_features", "proprio"}
        torch.testing.assert_close(
            obs["frozen_features"].float(), frames.mean(dim=(-2, -1))[:, None], atol=1e-3, rtol=0
        )
        obs = both[split][0][0]
        assert torch.equal(obs["visual"], frames)
        assert torch.equal(obs["frozen_features"], features[split][0][0]["frozen_features"])
