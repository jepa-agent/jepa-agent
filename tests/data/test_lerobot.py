"""LeRobot v3.0 converter + reader over tiny synthetic datasets (issue #114).

Parity here means bitwise: the mp4 kind stream-copies its sources (so a decoded
joined frame is the decoded source frame), and the frames kind re-encodes
losslessly. Every check compares the v3 path of a dataset class against the
legacy path over the same synthetic source. The converter writes one complete
dataset per split (``train/``, ``val/``, ...); the loaders read those folders
directly and never re-split. The sources deliberately carry edge cases (frames
past the recorded low-dim extent, a subset beyond train/val) so the main tests
cover them instead of dedicated ones.
"""

import hashlib
import json
import pickle
import sys
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
    from torchcodec.decoders import VideoDecoder
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
pq = pytest.importorskip("pyarrow.parquet")
iio = pytest.importorskip("imageio.v3")
pytest.importorskip("imageio_ffmpeg")

from jepa_agent.data.envs.ogbench import (  # noqa: E402
    OGBenchDataset,
    load_ogbench_slice_train_val,
)
from jepa_agent.data.envs.ogbench_cube_convert import (  # noqa: E402
    PROPRIO_H5_KEYS,
    split_episodes,
)
from jepa_agent.data.envs.ogbench_cube_convert import (  # noqa: E402
    convert as convert_cube_legacy,
)
from jepa_agent.data.envs.point_maze import (  # noqa: E402
    PointMazeDataset,
    load_point_maze_slice_train_val,
)
from jepa_agent.data.envs.pusht import PushTDataset, load_pusht_slice_train_val  # noqa: E402
from jepa_agent.data.envs.tworoom import TwoRoomDataset, load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.data.lerobot import (  # noqa: E402
    LeRobotV3Reader,
    convert_frames,
    convert_mp4,
    convert_ogbench_cube,
)
from jepa_agent.data.traj_dataset import TrajSubset, split_traj_datasets  # noqa: E402
from jepa_agent.data.video_io import read_frames  # noqa: E402


@pytest.fixture
def cube_data(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    src = tmp_path / "cube.h5"
    rng = np.random.default_rng(10)
    with h5py.File(src, "w") as f:
        f["ep_offset"] = np.arange(8) * 8
        f["ep_len"] = np.full(8, 8)
        for key, dim in [
            ("qpos", 21),
            ("qvel", 20),
            ("action", 5),
            *zip(PROPRIO_H5_KEYS, (3, 1, 1, 1, 1, 6, 6), strict=True),
        ]:
            f[key] = rng.standard_normal((64, dim)).astype(np.float32)
        f["action"][7::8] = np.nan
        f["reward"] = np.zeros(64, np.float32)
        f["pixels"] = rng.integers(0, 256, (64, 16, 16, 3), dtype=np.uint8)
    legacy, out = tmp_path / "legacy", tmp_path / "v3"
    convert_cube_legacy(src, legacy, val_fraction=0.5)
    # the tiny cap packs two of the ~11 KB episodes per video/data file, so the
    # dataset spans several files and each later file restarts at timestamp 0
    convert_ogbench_cube(
        src, out, val_fraction=0.5, workers=2, preset="ultrafast", chunk_cap_bytes=27_000
    )
    return src, legacy, out


# -- fixtures: PushT-family sources (mp4 kind) ----------------------------------------

SUBSETS = ("train", "val", "val_T_blur")  # val_T_blur: an extra subset of its own
N_TRAJ, T, H = 3, 8, 32  # 32 px keeps imageio from resizing to the macroblock grid
SHAPES = ["T", "L", "Z"]


def _write_episode_video(path, seed):
    g = torch.Generator().manual_seed(seed)
    frames = torch.randint(0, 256, (T, H, H, 3), dtype=torch.uint8, generator=g)
    iio.imwrite(path, frames.numpy(), fps=10, codec="libx264", output_params=["-crf", "10"])
    return frames


@pytest.fixture(scope="module")
def pusht_src(tmp_path_factory):
    """A {train,val,val_T_blur} PushT-layout dataset; returns (root, reference).

    val_T_blur's episode 0 records T-2 seq_length rows for its T-frame video, so
    the mp4 extra-video-frames path rides along in the main tests.
    """
    root = tmp_path_factory.mktemp("pusht_src")
    reference = {}
    for subset in SUBSETS:
        d = root / subset
        (d / "obses").mkdir(parents=True)
        g = torch.Generator().manual_seed(1000 + len(subset))
        reference[subset] = {
            "states": torch.randn(N_TRAJ, T, 5, generator=g),
            "rel_actions": torch.randn(N_TRAJ, T, 2, generator=g) * 0.2,
            "abs_actions": torch.randn(N_TRAJ, T, 2, generator=g) * 0.2,
            "velocities": torch.randn(N_TRAJ, T, 2, generator=g) * 0.2,
        }
        for name, tensor in reference[subset].items():
            torch.save(tensor, d / f"{name}.pth")
        seq = [T] * N_TRAJ
        if subset == "val_T_blur":
            seq[0] = T - 2
        with open(d / "seq_lengths.pkl", "wb") as f:
            pickle.dump(seq, f)
        with open(d / "shapes.pkl", "wb") as f:
            pickle.dump(list(SHAPES), f)
        with open(d / "plan_targets.pkl", "wb") as f:  # a copied extra the converter never reads
            pickle.dump([[float(i)] for i in range(N_TRAJ)], f)
        (d / "tokens.pth").write_bytes(b"unused derived cache")
        for i in range(N_TRAJ):
            _write_episode_video(
                d / "obses" / f"episode_{i:03d}.mp4", seed=(SUBSETS.index(subset) + 1) * 100 + i
            )
    return root, reference


@pytest.fixture(scope="module")
def pusht_v3(pusht_src, tmp_path_factory):
    root, _ = pusht_src
    out = tmp_path_factory.mktemp("pusht_v3") / "v3"
    convert_mp4(root, out, task="push the T block", robot_type="pusht_sim")
    return out


# -- fixtures: point-maze and wall sources (frames kind) --------------------------------

N_PM, T_PM, H_PM = 4, 8, 16
PM_SEQ = [8, 6, 8, 7]

N_WALL, T_WALL, T_WALL_FRAMES, H_WALL = 4, 6, 7, 16


@pytest.fixture(scope="module")
def pm_src(tmp_path_factory):
    """A point-maze layout: seq_lengths.pth plus per-episode uint8 frame tensors.

    Episode 0 stores two frames past its PM_SEQ length, so the raw
    extra-frames path rides along in the main tests.
    """
    root = tmp_path_factory.mktemp("pm_src")
    g = torch.Generator().manual_seed(7)
    actions = torch.rand(N_PM, T_PM, 2, generator=g) - 0.5
    states = torch.cumsum(actions, dim=1).repeat(1, 1, 2)
    torch.save(states, root / "states.pth")
    torch.save(actions, root / "actions.pth")
    torch.save(torch.tensor(PM_SEQ), root / "seq_lengths.pth")
    obs = root / "obses"
    obs.mkdir()
    for i in range(N_PM):
        n = PM_SEQ[i] + (2 if i == 0 else 0)
        frames = torch.randint(0, 256, (n, H_PM, H_PM, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, obs / f"episode_{i:03d}.pth")
    return root


@pytest.fixture(scope="module")
def pm_v3(pm_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("pm_v3") / "v3"
    convert_frames(
        pm_src, out, fps=10, task="reach the goal", robot_type="point_maze_sim", split_ratio=0.5
    )
    return out


@pytest.fixture(scope="module")
def wall_src(tmp_path_factory):
    """A two-room layout: no seq_lengths, one more frame than states/actions."""
    root = tmp_path_factory.mktemp("wall_src")
    g = torch.Generator().manual_seed(11)
    actions = torch.rand(N_WALL, T_WALL, 2, generator=g) - 0.5
    states = torch.cumsum(actions, dim=1) + 30
    torch.save(states, root / "states.pth")
    torch.save(actions, root / "actions.pth")
    torch.save(torch.rand(N_WALL, T_WALL, 1, generator=g) + 20, root / "door_locations.pth")
    torch.save(torch.rand(N_WALL, T_WALL, 1, generator=g) + 40, root / "wall_locations.pth")
    obs = root / "obses"
    obs.mkdir()
    for i in range(N_WALL):
        # stored CHW, like the released wall data; the extra frame has no state row
        frames = torch.randint(
            0, 256, (T_WALL_FRAMES, 3, H_WALL, H_WALL), dtype=torch.uint8, generator=g
        )
        torch.save(frames, obs / f"episode_{i:03d}.pth")
    return root


@pytest.fixture(scope="module")
def wall_v3(wall_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("wall_v3") / "v3"
    convert_frames(
        wall_src, out, fps=10, task="cross the wall", robot_type="wall_sim", split_ratio=0.5
    )
    return out


# -- shared helpers ----------------------------------------------------------------------


def _source_episodes(root, split):
    """The source episode indices a written split holds, in stored order."""
    sidecar = json.loads((root / split / "meta" / "jepa_agent.json").read_text())
    return [ep["source_episode"] for ep in sidecar["episodes"]]


def _split_of(root, episode):
    """The split folder that holds a source episode."""
    for split in ("train", "val"):
        if episode in _source_episodes(root, split):
            return split
    raise AssertionError(f"source episode {episode} is in no split of {root}")


def _windows(length, num_frames, frameskip):
    span = num_frames * frameskip
    return [range(s, s + span, frameskip) for s in range(length - span + 1)]


def _assert_item_equal(a, b):
    (obs_a, act_a, state_a, info_a), (obs_b, act_b, state_b, info_b) = a, b
    assert set(obs_a) == set(obs_b)
    for key in obs_a:
        assert torch.equal(obs_a[key], obs_b[key]), key
    assert torch.equal(act_a, act_b)
    assert torch.equal(state_a, state_b)
    assert info_a == info_b


def _compare_dataset(legacy, v3, num_frames, frameskip, legacy_eps=None):
    """v3 episode i against legacy episode ``legacy_eps[i]`` (default i), bitwise."""
    eps = list(range(len(legacy))) if legacy_eps is None else list(legacy_eps)
    assert len(v3) == len(eps)
    for i, e in enumerate(eps):
        length = int(legacy.get_seq_length(e))
        assert v3.get_seq_length(i) == length
        for window in _windows(length, num_frames, frameskip):
            _assert_item_equal(legacy.get_frames(e, window), v3.get_frames(i, window))


def _slice_keys(datasets, traj, source_episode):
    """Per split, the ``(source episode, window start)`` pairs, no decoding.

    Order-sensitive: a split folder lists episodes in the legacy split's
    order, so the slicer's item order must match it too.
    """
    keys = {}
    for split in ("train", "valid"):
        dset = traj[split]
        keys[split] = [
            (source_episode(split, dset, i), start) for i, start, _end in datasets[split].slices
        ]
    return keys


def _slice_items(datasets, traj, source_episode):
    """Per split, ``[(source episode, window start), item]`` pairs in slicer order."""
    items = {}
    for split in ("train", "valid"):
        slicer, dset = datasets[split], traj[split]
        items[split] = [
            ((source_episode(split, dset, i), start), slicer[j])
            for j, (i, start, _end) in enumerate(slicer.slices)
        ]
    return items


def _assert_slice_items_equal(legacy, legacy_traj, v3, v3_traj, v3_root):
    def legacy_key(split, dset, i):
        d = legacy_traj[split]
        return d.indices[i] if isinstance(d, TrajSubset) else i

    def v3_key(split, dset, i):
        return _source_episodes(v3_root, "train" if split == "train" else "val")[i]

    legacy_items = _slice_items(legacy, legacy_traj, legacy_key)
    v3_items = _slice_items(v3, v3_traj, v3_key)
    assert set(legacy_items) == set(v3_items) == {"train", "valid"}
    for split in ("train", "valid"):  # membership and order per split, not pooled
        assert [key for key, _ in legacy_items[split]] == [key for key, _ in v3_items[split]], split
        for (key, a), (_key, b) in zip(legacy_items[split], v3_items[split], strict=True):
            assert torch.equal(a[0]["visual"], b[0]["visual"]), (split, key)
            assert torch.equal(a[0]["proprio"], b[0]["proprio"]), (split, key)
            assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]), (split, key)


def _write_pusht_lowdim(subset_dir, n, t, seed):
    subset_dir.mkdir(parents=True)
    (subset_dir / "obses").mkdir()
    g = torch.Generator().manual_seed(seed)
    for name, dim in (
        ("states", 5),
        ("rel_actions", 2),
        ("abs_actions", 2),
        ("velocities", 2),
    ):
        torch.save(torch.randn(n, t, dim, generator=g), subset_dir / f"{name}.pth")
    with open(subset_dir / "seq_lengths.pkl", "wb") as f:
        pickle.dump([t] * n, f)


def _float_pm_src(root):
    root.mkdir(parents=True)
    g = torch.Generator().manual_seed(3)
    torch.save(torch.randn(2, 6, 4, generator=g), root / "states.pth")
    torch.save(torch.randn(2, 6, 2, generator=g), root / "actions.pth")
    torch.save(torch.tensor([6, 6]), root / "seq_lengths.pth")
    obs = root / "obses"
    obs.mkdir()
    for i in range(2):
        frames = torch.rand(6, H_PM, H_PM, 3, generator=g) * 255  # non-integer floats
        torch.save(frames, obs / f"episode_{i:03d}.pth")
    return root


# -- conversion: mp4 kind -----------------------------------------------------------------


def test_mp4_conversion(pusht_src, pusht_v3):
    """The mp4 kind: layout, per-subset tables and video, and the root manifest.

    Video frames past an episode's seq_length (val_T_blur's episode 0) keep
    their row with ``valid=False`` and zeroed low-dim.
    """
    root, reference = pusht_src
    assert {p.name for p in pusht_v3.iterdir()} == {
        *SUBSETS,
        "manifest.json",
        "README.md",
    }
    readme = (pusht_v3 / "README.md").read_text()
    assert "Train on `train`, report on `val`." in readme
    assert all(f"`{s}/`" in readme for s in SUBSETS)

    for subset in SUBSETS:
        reader = LeRobotV3Reader(pusht_v3 / subset)
        assert reader.num_episodes == N_TRAJ
        assert reader.episode_lengths == [T] * N_TRAJ  # every video frame keeps its row
        valid = [T - 2] + [T] * (N_TRAJ - 1) if subset == "val_T_blur" else [T] * N_TRAJ
        assert reader.valid_counts == valid
        assert reader.episode_field("shape") == list(SHAPES)
        for name, key in (
            ("observation.state", "states"),
            ("observation.velocity", "velocities"),
            ("action", "rel_actions"),
            ("action.absolute", "abs_actions"),
        ):
            got = reader.column(name)
            for i, v in enumerate(valid):
                # valid rows are the source rows; rows past them are zeros
                assert torch.equal(got[i, :v], reference[subset][key][i, :v]), (subset, name, i)
                assert torch.equal(got[i, v:], torch.zeros_like(got[i, v:])), (subset, name, i)
        for i in range(N_TRAJ):
            # frames decode to exactly what the source episode mp4 decodes to
            source = root / subset / "obses" / f"episode_{i:03d}.mp4"
            want = read_frames(source, list(range(T)))
            got = reader.frames(i, list(range(T)))
            assert got.dtype == torch.uint8 and got.shape == (T, H, H, 3), (subset, i)
            assert torch.equal(got, want), (subset, i)

        video = next((pusht_v3 / subset / "videos" / "observation.image" / "chunk-000").glob("*"))
        assert VideoDecoder(str(video)).metadata.average_fps == 10.0  # exactly, not 10.01
        info = json.loads((pusht_v3 / subset / "meta" / "info.json").read_text())
        assert info["splits"] == {subset: f"0:{N_TRAJ}"}
        sidecar = json.loads((pusht_v3 / subset / "meta" / "jepa_agent.json").read_text())
        assert sidecar["split"] == subset
        assert sidecar["parent"] == pusht_v3.name
        assert [ep["source_episode"] for ep in sidecar["episodes"]] == list(range(N_TRAJ))

    manifest = json.loads((pusht_v3 / "manifest.json").read_text())
    files = {p.relative_to(pusht_v3).as_posix() for p in pusht_v3.rglob("*") if p.is_file()}
    assert set(manifest["outputs"]) == files - {"manifest.json"}
    for rel, sha in manifest["outputs"].items():  # every output file hashed, correctly
        assert sha == hashlib.sha256((pusht_v3 / rel).read_bytes()).hexdigest(), rel
    sources = set()  # every source read: low-dim, lengths, shapes, extras, episode mp4s
    for subset in SUBSETS:
        assert not (pusht_v3 / subset / "meta" / "jepa_agent" / "tokens.pth").exists()
        sources |= {
            root / subset / name
            for name in (
                "states.pth",
                "rel_actions.pth",
                "abs_actions.pth",
                "velocities.pth",
                "seq_lengths.pkl",
                "shapes.pkl",
                "plan_targets.pkl",
            )
        }
        sources |= set((root / subset / "obses").glob("episode_*.mp4"))
    assert set(manifest["sources"]) == {str(p) for p in sources}
    for p in sources:
        assert manifest["sources"][str(p)] == hashlib.sha256(p.read_bytes()).hexdigest(), p
    # extras are copied into their split's meta/jepa_agent/, and hashed as outputs
    extra = pusht_v3 / "train" / "meta" / "jepa_agent" / "plan_targets.pkl"
    assert extra.is_file()
    assert manifest["outputs"]["train/meta/jepa_agent/plan_targets.pkl"] == (
        hashlib.sha256(extra.read_bytes()).hexdigest()
    )


# -- conversion: frames kind ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pm", "wall", "cube"])
def test_frames_conversion(kind, request, tmp_path):
    """The frames kind: split membership equals ``split_traj_datasets`` (its
    split_ratio/split_seed are plumbed through), and every stored frame —
    including ones past the recorded low-dim extent — keeps its row and
    decodes bitwise. The cube case checks its fixed split and its multi-file
    packing: an episode in a later file decodes bitwise, with a
    ``from_timestamp`` on that file's frame grid."""
    legacy: Any
    if kind == "cube":
        src, legacy_root, out = request.getfixturevalue("cube_data")
        train, val = split_episodes(8, 0.5, 42)
        assert _source_episodes(out, "train") == train
        assert _source_episodes(out, "val") == val
        for split, offset in (("train", 0), ("val", len(train))):
            # two episodes per file (the fixture's tiny cap): later files carry
            # file_index > 0, their own data rows and a fresh from_timestamp
            assert len(list((out / split / "videos").rglob("*.mp4"))) == 2
            assert len(list((out / split / "data").rglob("*.parquet"))) == 2
            reader = LeRobotV3Reader(out / split)
            assert len(reader.info["features"]["observation.proprio"]["names"]) == 19
            assert len(reader.info["features"]["observation.state"]["names"]) == 41
            episodes = pq.read_table(out / split / "meta/episodes/chunk-000/file-000.parquet")
            files = episodes.column("videos/observation.image/file_index").to_pylist()
            from_ts = episodes.column("videos/observation.image/from_timestamp").to_pylist()
            later = [i for i, file in enumerate(files) if file > 0]
            assert later
            for i in later:
                assert abs(from_ts[i] * reader.fps - round(from_ts[i] * reader.fps)) < 1e-9
                # the legacy collection numbers episodes train-then-val
                want = torch.load(
                    legacy_root / "obses" / f"episode_{offset + i:03d}.pth", weights_only=True
                )
                assert torch.equal(
                    reader.frames(i, list(range(reader.episode_lengths[i]))), want
                ), i
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["sources"] == {str(src): hashlib.sha256(src.read_bytes()).hexdigest()}
        return
    if kind == "pm":
        src = request.getfixturevalue("pm_src")
        ratio, seed = 0.7, 7  # not the defaults: proves the args reach the split
        out = tmp_path / "out"
        convert_frames(src, out, fps=10, split_ratio=ratio, split_seed=seed)
        legacy = PointMazeDataset(data_path=str(src))
        columns = {
            "observation.state": torch.load(src / "states.pth", weights_only=True),
            "action": torch.load(src / "actions.pth", weights_only=True),
        }
        stored = [PM_SEQ[e] + (2 if e == 0 else 0) for e in range(N_PM)]
    else:
        src = request.getfixturevalue("wall_src")
        out = request.getfixturevalue("wall_v3")  # converted at 0.5 / default seed 42
        ratio, seed = 0.5, 42
        legacy = TwoRoomDataset(data_path=str(src))
        columns = {
            "observation.state": torch.load(src / "states.pth", weights_only=True),
            "action": torch.load(src / "actions.pth", weights_only=True),
            "layout.door": torch.load(src / "door_locations.pth", weights_only=True),
            "layout.wall": torch.load(src / "wall_locations.pth", weights_only=True),
        }
        stored = [T_WALL_FRAMES] * N_WALL

    want_train, want_val = split_traj_datasets(legacy, train_fraction=ratio, random_seed=seed)
    train, val = _source_episodes(out, "train"), _source_episodes(out, "val")
    assert train == want_train.indices  # the legacy split's order, not ascending
    assert val == want_val.indices
    assert not set(train) & set(val)  # no source episode in both splits
    assert set(train) | set(val) == set(range(len(legacy)))

    valid = [int(legacy.get_seq_length(e)) for e in range(len(legacy))]
    for split, episodes in (("train", train), ("val", val)):
        info = json.loads((out / split / "meta" / "info.json").read_text())
        assert info["splits"] == {split: f"0:{len(episodes)}"}  # true for that dataset
        sidecar = json.loads((out / split / "meta" / "jepa_agent.json").read_text())
        assert sidecar["split_rule"] == {
            "ratio": ratio,
            "seed": seed,
            "source_episodes": len(legacy),
        }
        reader = LeRobotV3Reader(out / split)
        assert reader.num_episodes == len(episodes)
        assert reader.episode_lengths == [stored[e] for e in episodes]
        assert reader.valid_counts == [valid[e] for e in episodes]
        for name, source in columns.items():
            got = reader.column(name)
            for i, e in enumerate(episodes):
                # valid rows are the source rows; rows past them are zeros
                assert torch.equal(got[i, : valid[e]], source[e, : valid[e]].float()), (name, e)
                assert torch.equal(got[i, valid[e] :], torch.zeros_like(got[i, valid[e] :])), (
                    name,
                    e,
                )
        for i, e in enumerate(episodes):
            want = torch.load(src / "obses" / f"episode_{e:03d}.pth", weights_only=True)
            if kind == "wall":  # stored CHW, like the released wall data
                want = want.permute(0, 2, 3, 1)
            assert torch.equal(reader.frames(i, list(range(stored[e]))), want), e


# -- parity: legacy vs v3 dataset classes --------------------------------------------------


@pytest.mark.parametrize("kind", ["pusht", "point_maze", "wall", "cube"])
def test_loader_parity(kind, request):
    """The dataset classes over a v3 root match the legacy path bitwise, per
    split (pusht over every relative/with_velocity combination), under
    ``n_rollout``, and in their ``get_all_actions``; the factories normalize
    with one set of statistics over both splits, matching the legacy
    loaders' bitwise."""
    legacy: Any
    if kind == "cube":
        _, legacy_root, out = request.getfixturevalue("cube_data")
        kwargs: dict[str, Any] = dict(
            transform=None,
            env_name="ogbench_cube_single",
            num_hist=2,
            num_pred=1,
            train_splits=["expert"],
            val_splits=["val-expert"],
        )
        old: Any
        new: Any
        old_slices, old = load_ogbench_slice_train_val(data_path=str(legacy_root), **kwargs)
        new_slices, new = load_ogbench_slice_train_val(
            data_path=str(out), split_ratio=0.1, **kwargs
        )
        for split in ("train", "valid"):
            for i in range(len(old[split])):
                _assert_item_equal(old[split][i], new[split][i])
            assert torch.equal(
                torch.cat([old[split][i][1] for i in range(len(old[split]))]),
                new[split].get_all_actions(),
            )
            for name in ("action", "state", "proprio"):
                for stat in ("mean", "std"):
                    assert torch.equal(
                        getattr(old[split], f"{name}_{stat}"), getattr(new[split], f"{name}_{stat}")
                    )
            assert len(old_slices[split]) == len(new_slices[split])
            # Slicer order is randomized; compare each window through its episode.
            for i, start, end in new_slices[split].slices:
                _assert_item_equal(
                    new[split].get_frames(i, range(start, end)),
                    old[split].dataset.get_frames(old[split].indices[i], range(start, end)),
                )
        with pytest.raises(ValueError, match="pass its parent"):
            load_ogbench_slice_train_val(data_path=str(out / "train"), **kwargs)
        head = OGBenchDataset("ogbench_cube_single", str(out / "train"), n_rollout=1)
        assert len(head) == 1
        return
    if kind == "pusht":
        root, _ = request.getfixturevalue("pusht_src")
        out = request.getfixturevalue("pusht_v3")
        for subset in SUBSETS:
            for relative in (True, False):
                for with_velocity in (True, False):
                    legacy = PushTDataset(
                        data_path=root / subset, relative=relative, with_velocity=with_velocity
                    )
                    v3 = PushTDataset(
                        data_path=out / subset, relative=relative, with_velocity=with_velocity
                    )
                    _compare_dataset(legacy, v3, num_frames=3, frameskip=1)
                    _compare_dataset(legacy, v3, num_frames=2, frameskip=2)
                    assert torch.equal(v3.get_all_actions(), legacy.get_all_actions())
            legacy = PushTDataset(data_path=root / subset, n_rollout=1)
            v3 = PushTDataset(data_path=out / subset, n_rollout=1)
            assert len(legacy) == len(v3) == 1  # keeps the first episode of the split
            _compare_dataset(legacy, v3, num_frames=3, frameskip=1)
    else:
        if kind == "point_maze":
            src = request.getfixturevalue("pm_src")
            out = request.getfixturevalue("pm_v3")
            legacy = PointMazeDataset(data_path=str(src))
            lengths_of = PM_SEQ  # valid rows are the seq_length rows
        else:
            src = request.getfixturevalue("wall_src")
            out = request.getfixturevalue("wall_v3")
            legacy = TwoRoomDataset(data_path=str(src))
            lengths_of = [T_WALL] * N_WALL  # the padded 7th row is excluded
        for split in ("train", "val"):
            episodes = _source_episodes(out, split)
            v3_cls: Any = PointMazeDataset if kind == "point_maze" else TwoRoomDataset
            v3 = v3_cls(data_path=str(out / split))
            _compare_dataset(legacy, v3, num_frames=3, frameskip=1, legacy_eps=episodes)
            _compare_dataset(legacy, v3, num_frames=2, frameskip=2, legacy_eps=episodes)
            assert torch.equal(
                v3.get_all_actions(),
                torch.cat([legacy.actions[e, : lengths_of[e]] for e in episodes]),
            )
            head = v3_cls(data_path=str(out / split), n_rollout=1)
            assert len(head) == 1  # keeps the first episode of the split
            _compare_dataset(legacy, head, num_frames=3, frameskip=1, legacy_eps=episodes[:1])
            if kind == "wall":  # a split smaller than n_rollout: len is the count loaded
                big = v3_cls(data_path=str(out / split), n_rollout=len(episodes) + 5)
                assert len(big) == len(episodes)
                _compare_dataset(legacy, big, num_frames=3, frameskip=1, legacy_eps=episodes)
        # the factories normalize with one set of statistics over both splits
        # together — bitwise the legacy loaders' over the whole dataset (a
        # dataset constructed directly on one split folder uses that split's own)
        factory: Any = (
            load_point_maze_slice_train_val
            if kind == "point_maze"
            else load_tworoom_slice_train_val
        )
        _legacy_norm, legacy_norm_traj = factory(
            transform=None,
            n_rollout=None,
            data_path=str(src),
            normalize_action=True,
            split_ratio=0.5,
        )
        _v3_norm, v3_norm_traj = factory(
            transform=None,
            n_rollout=None,
            data_path=str(out),
            normalize_action=True,
            split_ratio=0.5,
        )
        for split in ("train", "valid"):
            for name in ("action", "state", "proprio"):
                assert torch.equal(
                    getattr(v3_norm_traj[split], f"{name}_mean"),
                    getattr(legacy_norm_traj[split], f"{name}_mean"),
                ), (kind, split, name)
                assert torch.equal(
                    getattr(v3_norm_traj[split], f"{name}_std"),
                    getattr(legacy_norm_traj[split], f"{name}_std"),
                ), (kind, split, name)


# -- parity: legacy vs v3 slice factories ---------------------------------------------------


@pytest.mark.parametrize("kind", ["pusht", "point_maze", "wall"])
def test_slice_train_val_parity(kind, request):
    """The factories give the same (source episode, frame) -> item sets as the
    legacy loaders; a v3 root is never re-split, whatever ``split_ratio`` says,
    and both splits share the legacy loaders' normalization statistics."""
    common = {
        "transform": None,
        "n_rollout": None,
        "normalize_action": True,
        "num_hist": 2,
        "num_pred": 1,
        "frameskip": 2,
    }
    factory: Any
    if kind == "pusht":
        factory, extra = load_pusht_slice_train_val, {}
        legacy_root = request.getfixturevalue("pusht_src")[0]
    elif kind == "point_maze":
        factory, extra = load_point_maze_slice_train_val, {"split_ratio": 0.5}
        legacy_root = request.getfixturevalue("pm_src")
    else:
        factory, extra = load_tworoom_slice_train_val, {"split_ratio": 0.5}
        legacy_root = request.getfixturevalue("wall_src")
    v3_root = request.getfixturevalue(
        {"pusht": "pusht_v3", "point_maze": "pm_v3", "wall": "wall_v3"}[kind]
    )

    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    legacy, legacy_traj = factory(data_path=str(legacy_root), **common, **extra)
    np.random.seed(0)  # noqa: NPY002
    v3, v3_traj = factory(data_path=str(v3_root), **common, **extra)
    assert set(v3) == {"train", "valid"}
    _assert_slice_items_equal(legacy, legacy_traj, v3, v3_traj, v3_root)
    for split in ("train", "valid"):  # one set of statistics, shared by both splits
        for name in ("action", "state", "proprio"):
            assert torch.equal(
                getattr(v3_traj[split], f"{name}_mean"),
                getattr(legacy_traj[split], f"{name}_mean"),
            ), (kind, split, name)
            assert torch.equal(
                getattr(v3_traj[split], f"{name}_std"),
                getattr(legacy_traj[split], f"{name}_std"),
            ), (kind, split, name)

    if kind != "pusht":  # the written folders win over split_ratio

        def v3_key(split, dset, i):
            return _source_episodes(v3_root, "train" if split == "train" else "val")[i]

        def keys_at(ratio):
            np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
            datasets, traj = factory(data_path=str(v3_root), **common, split_ratio=ratio)
            return _slice_keys(datasets, traj, v3_key)

        keys_025, keys_075 = keys_at(0.25), keys_at(0.75)  # each split separately
        assert set(keys_025) == set(keys_075) == {"train", "valid"}
        assert keys_025["train"] == keys_075["train"]
        assert keys_025["valid"] == keys_075["valid"]


# -- converter guards ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "mismatched_streams",
        "missing_episode",
        "extra_episode",
        "empty_split",
        "float_frames",
        "gapped_frames",
        "v3_split_folder",
        "no_ffmpeg",
    ],
)
def test_refusals(case, request, tmp_path, monkeypatch):
    if case == "mismatched_streams":
        src = tmp_path / "train"
        (src / "obses").mkdir(parents=True)
        torch.save(torch.randn(2, 6, 5), src / "states.pth")
        torch.save(torch.randn(2, 6, 2), src / "rel_actions.pth")
        torch.save(torch.randn(2, 6, 2), src / "abs_actions.pth")
        torch.save(torch.randn(2, 6, 2), src / "velocities.pth")
        with open(src / "seq_lengths.pkl", "wb") as f:
            pickle.dump([6, 6], f)
        iio.imwrite(src / "obses" / "episode_000.mp4", np.zeros((6, H, H, 3), np.uint8), fps=10)
        iio.imwrite(
            src / "obses" / "episode_001.mp4", np.zeros((6, H, H // 2, 3), np.uint8), fps=10
        )
        with pytest.raises(ValueError, match="streams differ"):
            convert_mp4(tmp_path, tmp_path / "out")
    elif case in ("missing_episode", "extra_episode"):
        src = tmp_path / "train"
        _write_pusht_lowdim(src, n=3, t=T, seed=9)
        numbers: tuple[int, ...]
        if case == "missing_episode":
            numbers = (0, 2)  # episode 1 missing
        else:
            numbers = (0, 1, 2, 3)  # 4 mp4s, 3 low-dim episodes
        for number in numbers:
            _write_episode_video(src / "obses" / f"episode_{number:03d}.mp4", seed=90 + number)
        with pytest.raises(ValueError, match="does not cover"):
            convert_mp4(tmp_path, tmp_path / "out")
    elif case == "empty_split":
        pm_src = request.getfixturevalue("pm_src")
        with pytest.raises(ValueError, match="is empty"):
            convert_frames(pm_src, tmp_path / "out", fps=10, split_ratio=1.0)
    elif case == "float_frames":
        src = _float_pm_src(tmp_path / "src")
        with pytest.raises(ValueError, match="round_float"):
            convert_frames(src, tmp_path / "out")
    elif case == "gapped_frames":
        src = tmp_path / "src"
        src.mkdir()
        torch.save(torch.zeros(3, 6, 2), src / "states.pth")
        torch.save(torch.zeros(3, 6, 2), src / "actions.pth")
        torch.save(torch.tensor([6, 6, 6]), src / "seq_lengths.pth")
        obs = src / "obses"
        obs.mkdir()
        for number in (0, 2):  # episode 1 missing
            torch.save(
                torch.zeros(6, H_PM, H_PM, 3, dtype=torch.uint8), obs / f"episode_{number:03d}.pth"
            )
        with pytest.raises(ValueError, match="does not cover"):
            convert_frames(src, tmp_path / "out")
    elif case == "no_ffmpeg":  # torchcodec without FFmpeg shared libraries
        src = tmp_path / "train"
        _write_pusht_lowdim(src, n=1, t=T, seed=1)
        _write_episode_video(src / "obses" / "episode_000.mp4", seed=1)
        monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)  # import fails
        with pytest.raises(RuntimeError, match="FFmpeg shared libraries"):
            convert_mp4(tmp_path, tmp_path / "out")
    else:  # a single v3 split folder is not a v3 root; each factory refuses it
        with pytest.raises(ValueError, match="pass its parent"):
            load_pusht_slice_train_val(
                transform=None, data_path=str(request.getfixturevalue("pusht_v3") / "train")
            )
        with pytest.raises(ValueError, match="pass its parent"):
            load_point_maze_slice_train_val(
                transform=None, data_path=str(request.getfixturevalue("pm_v3") / "train")
            )
        wall_train = request.getfixturevalue("wall_v3") / "train"
        for split_mode in ("random", "folder"):  # the check precedes both modes
            with pytest.raises(ValueError, match="pass its parent"):
                load_tworoom_slice_train_val(
                    transform=None, data_path=str(wall_train), split_mode=split_mode
                )


# -- float-frame policy --------------------------------------------------------------------


def test_float_frames_round(tmp_path):
    """``round_float=True`` stores the rounded frames bitwise; the written image
    statistics equal stacking the sampled frames (computed running, so the
    frames never sit in memory) to within float64 rounding."""
    src = _float_pm_src(tmp_path / "src")
    out = tmp_path / "out"
    convert_frames(src, out, round_float=True, stats_frame_stride=3)
    split = _split_of(out, 0)
    reader = LeRobotV3Reader(out / split)
    i = _source_episodes(out, split).index(0)
    want = torch.load(src / "obses" / "episode_000.pth", weights_only=True).round().to(torch.uint8)
    assert torch.equal(reader.frames(i, list(range(6))), want)
    # the split's video decodes bitwise (above), so its every-3rd frame in
    # stored order is exactly the frame set the converter sampled
    stored = torch.cat(
        [reader.frames(j, list(range(length))) for j, length in enumerate(reader.episode_lengths)]
    )
    x = stored[::3].numpy().astype(np.float64) / 255.0
    stats = json.loads((out / split / "meta" / "stats.json").read_text())["observation.image"]
    assert stats["count"] == [len(x)]
    for key, reference in (
        ("min", x.min((0, 1, 2))),
        ("max", x.max((0, 1, 2))),
        ("mean", x.mean((0, 1, 2))),
        ("std", x.std((0, 1, 2))),  # the same ddof=0 as the running computation
    ):
        assert np.allclose(stats[key], reference, rtol=1e-10, atol=1e-12), key


def test_cube_plan_composes():
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="jepa_agent.configs", version_base=None):
        cfg = compose(config_name="plan_ogbench_cube_lewm")
    assert cfg.env.name == "ogbench_cube_single"
    assert cfg.task_source == "dset" and cfg.goal_H == 25
    assert cfg.max_replans * cfg.agent.n_taken_env_steps == 50
    assert cfg.success_check == "every_env_step"
    assert (cfg.planner.num_samples, cfg.planner.topk, cfg.planner.opt_steps) == (300, 30, 10)
    assert cfg.planner.horizon_env_steps == 25
    assert not cfg.min_start_measures and not cfg.min_mean_measures
