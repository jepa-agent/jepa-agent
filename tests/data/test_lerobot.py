"""LeRobot v3.0 converter, reader and the env loaders over tiny synthetic sources.

Equality here is bitwise: the mp4 kind stream-copies its sources (so a decoded
joined frame is the decoded source frame), and the frames kind re-encodes
losslessly. The converter writes one complete dataset per split (``train/``,
``val/``, ...); the loaders read those folders directly and never re-split, and
every loader's items are checked against the source rows and frames. The
sources deliberately carry edge cases (frames past the recorded low-dim extent,
a subset beyond train/val) so the main tests cover them instead of dedicated ones.
"""

import hashlib
import json
import logging
import os
import pickle
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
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

from jepa_agent.data.collection import load_collection_slice_train_val  # noqa: E402
from jepa_agent.data.envs.dmc import check_manifest, load_dmc_slice_train_val  # noqa: E402
from jepa_agent.data.envs.metaworld import load_metaworld_slice_train_val  # noqa: E402
from jepa_agent.data.envs.ogbench import load_ogbench_slice_train_val  # noqa: E402
from jepa_agent.data.envs.ogbench_cube_convert import (  # noqa: E402
    PROPRIO_H5_KEYS,
    split_episodes,
)
from jepa_agent.data.envs.point_maze import load_point_maze_slice_train_val  # noqa: E402
from jepa_agent.data.envs.pusht import PushTDataset, load_pusht_slice_train_val  # noqa: E402
from jepa_agent.data.envs.tworoom import load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.data.lerobot import (  # noqa: E402
    LeRobotV3Reader,
    convert_frames,
    convert_mp4,
    convert_ogbench_cube,
)
from jepa_agent.data.stats import STATS_KEYS  # noqa: E402
from jepa_agent.data.traj_dataset import split_traj_datasets  # noqa: E402
from jepa_agent.envs.dmc.spec import get_task_spec  # noqa: E402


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
    out = tmp_path / "v3"
    # the tiny cap packs two of the ~11 KB episodes per video/data file, so the
    # dataset spans several files and each later file restarts at timestamp 0
    convert_ogbench_cube(
        src, out, val_fraction=0.5, workers=2, preset="ultrafast", chunk_cap_bytes=27_000
    )
    return src, out


def _cube_episode(src, e):
    """Source episode ``e`` of the cube file: states, outgoing actions, proprio, frames."""
    import h5py

    with h5py.File(src, "r") as f:
        lo, n = int(f["ep_offset"][e]), int(f["ep_len"][e])
        rows = slice(lo, lo + n)
        action = torch.from_numpy(f["action"][rows]).nan_to_num(0.0)
        return {
            "state": torch.from_numpy(np.concatenate([f["qpos"][rows], f["qvel"][rows]], 1)),
            "action": action,
            "proprio": torch.from_numpy(
                np.concatenate([f[k][rows].reshape(n, -1) for k in PROPRIO_H5_KEYS], 1)
            ),
            "visual": torch.from_numpy(f["pixels"][rows]),
        }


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
    extra-frames path rides along in the main tests. The states are float64,
    as in the medium-maze release: stored float64, served float32.
    """
    root = tmp_path_factory.mktemp("pm_src")
    g = torch.Generator().manual_seed(7)
    actions = torch.rand(N_PM, T_PM, 2, generator=g) - 0.5
    states = torch.cumsum(actions, dim=1).repeat(1, 1, 2).double()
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


# -- fixtures: DMC and Meta-World sources (frames kind, collector manifests) ------------

N_DMC, T_DMC, H_DMC = 6, 8, 8
N_MW, T_MW, S_MW, H_MW = 4, 6, 44, 8  # S: obs 39 + success 1 + qpos 2 + qvel 2
MW_SEQ = [6, 5, 6, 4]


def _dmc_manifest(**conventions):
    spec = get_task_spec("dmc_reacher_hard")
    return {
        "format": "jepa_agent.dmc.v1",
        "env_name": spec.env_name,
        "suite": {"domain": spec.domain, "task": spec.task},
        "state_layout": spec.state_layout,
        "states": {"shape": [spec.state_dim], "dtype": "float64"},
        "goal": spec.goal_contract,
        "conventions": {
            "control_steps_per_frame": 2,
            "proprio": {"source": "state", "slice": [0, spec.state_dim]},
            "native_target_visible": spec.native_target_visible,
            **conventions,
        },
    }


@pytest.fixture(scope="module")
def dmc_src(tmp_path_factory):
    """The DMC collector's raw layout: a float64 replay master and its manifest."""
    root = tmp_path_factory.mktemp("dmc_src")
    (root / "obses").mkdir()
    g = torch.Generator().manual_seed(5)
    torch.save(torch.randn(N_DMC, T_DMC, 4, dtype=torch.float64, generator=g), root / "states.pth")
    torch.save(torch.rand(N_DMC, T_DMC, 2, generator=g) * 2 - 1, root / "actions.pth")
    torch.save(torch.full((N_DMC,), T_DMC), root / "seq_lengths.pth")
    for e in range(N_DMC):
        frames = torch.randint(0, 256, (T_DMC, H_DMC, H_DMC, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, root / "obses" / f"episode_{e:06d}.pth")
    (root / "manifest.json").write_text(json.dumps(_dmc_manifest()))
    return root


@pytest.fixture(scope="module")
def dmc_v3(dmc_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("dmc_v3") / "v3"
    convert_frames(dmc_src, out, fps=25, split_ratio=0.5, preset="ultrafast")
    return out


@pytest.fixture(scope="module")
def mw_src(tmp_path_factory):
    """The Meta-World collector's raw layout: separate proprios, variable lengths."""
    root = tmp_path_factory.mktemp("mw_src")
    (root / "obses").mkdir()
    g = torch.Generator().manual_seed(6)
    states = torch.zeros(N_MW, T_MW, S_MW)
    for e, n in enumerate(MW_SEQ):
        states[e, :n] = torch.randn(n, S_MW, generator=g)
        frames = torch.randint(0, 256, (n, H_MW, H_MW, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, root / "obses" / f"episode_{e:03d}.pth")
    torch.save(states, root / "states.pth")
    torch.save(torch.randn(N_MW, T_MW, 4, generator=g), root / "actions.pth")
    torch.save(torch.randn(N_MW, T_MW, 4, generator=g), root / "proprios.pth")
    torch.save(torch.tensor(MW_SEQ), root / "seq_lengths.pth")
    (root / "manifest.json").write_text(json.dumps({"env_name": "metaworld_reach"}))
    return root


@pytest.fixture(scope="module")
def mw_v3(mw_src, tmp_path_factory):
    out = tmp_path_factory.mktemp("mw_v3") / "v3"
    convert_frames(mw_src, out, fps=80, split_ratio=0.5, preset="ultrafast")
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


def _decode(path, indices):
    """Frames of a video file by position, uint8 ``(T, H, W, C)``."""
    decoder = VideoDecoder(str(path), dimension_order="NHWC", seek_mode="exact")
    return decoder.get_frames_at(indices=list(indices)).data


def _split_membership(n, ratio, seed):
    """``split_traj_datasets``' train/val episode indices for an n-episode dataset."""
    train, val = split_traj_datasets(range(n), train_fraction=ratio, random_seed=seed)  # type: ignore[arg-type]
    return list(train.indices), list(val.indices)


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
            want = _decode(source, range(T))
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
        episodes = pq.read_table(pusht_v3 / subset / "meta/episodes/chunk-000/file-000.parquet")
        # per-episode stats under stock LeRobot's names, counting valid rows only
        assert episodes["stats/observation.state/count"].to_pylist() == [[v] for v in valid]
        assert "stats/action/mean" in episodes.column_names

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


def test_cube_named_splits(tmp_path):
    """``splits`` writes the named splits in order with the given source episodes
    (two may share episodes), and a float64 qpos/qvel stays float64 bit for bit."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    src = tmp_path / "cube.h5"
    rng = np.random.default_rng(11)
    with h5py.File(src, "w") as f:
        f["ep_offset"] = np.arange(6) * 6
        f["ep_len"] = np.full(6, 6)
        for key, dim in [
            ("qpos", 21),
            ("qvel", 20),
            *zip(PROPRIO_H5_KEYS, (3, 1, 1, 1, 1, 6, 6), strict=True),
        ]:
            f[key] = rng.standard_normal((36, dim))  # float64, as in LeWM's file
        f["action"] = rng.standard_normal((36, 5)).astype(np.float32)
        f["action"][5::6] = np.nan
        f["reward"] = np.zeros(36)
        f["pixels"] = rng.integers(0, 256, (36, 16, 16, 3), dtype=np.uint8)
    out = tmp_path / "v3"
    splits = {"train": [0, 1, 2], "val": [4], "planning": [4, 5]}
    # a tiny cap so train spans several files
    summary = convert_ogbench_cube(
        src, out, splits=splits, workers=2, preset="ultrafast", chunk_cap_bytes=20_000
    )
    assert summary["splits"] == {"train": 3, "val": 1, "planning": 2}
    assert len(list((out / "train" / "videos").rglob("*.mp4"))) >= 2
    assert json.loads((out / "manifest.json").read_text())["splits"] == list(splits)
    for split, ids in splits.items():
        assert _source_episodes(out, split) == ids
        reader = LeRobotV3Reader(out / split)
        states = reader.column("observation.state")
        assert states.dtype == torch.float64
        for i, e in enumerate(ids):
            want = _cube_episode(src, e)
            n = reader.episode_lengths[i]
            assert torch.equal(states[i, :n], want["state"])
            assert torch.equal(reader.column("action")[i, :n], want["action"])
            assert torch.equal(reader.frames(i, list(range(n))), want["visual"])
    # the loader keeps the float64 states too
    _, datasets = load_ogbench_slice_train_val(
        None, "ogbench_cube_single", str(out), val_splits=("planning",), normalize_action=False
    )
    planning: Any = datasets["valid"]
    assert planning.states.dtype == torch.float64
    assert torch.equal(planning.states[1, :6], _cube_episode(src, 5)["state"])
    with pytest.raises(ValueError, match="repeats or names unknown"):
        convert_ogbench_cube(src, tmp_path / "bad", splits={"train": [0, 6]})
    with pytest.raises(ValueError, match="one plain folder name"):
        convert_ogbench_cube(src, tmp_path / "bad", splits={"../train": [0]})


@pytest.mark.parametrize("kind", ["pm", "wall", "cube"])
def test_frames_conversion(kind, request, tmp_path):
    """The frames kind: split membership equals ``split_traj_datasets`` (its
    split_ratio/split_seed are plumbed through), and every stored frame —
    including ones past the recorded low-dim extent — keeps its row and
    decodes bitwise. The cube case checks its fixed split and its multi-file
    packing: an episode in a later file decodes bitwise, with a
    ``from_timestamp`` on that file's frame grid."""
    if kind == "cube":
        src, out = request.getfixturevalue("cube_data")
        train, val = split_episodes(8, 0.5, 42)
        assert _source_episodes(out, "train") == train
        assert _source_episodes(out, "val") == val
        for split in ("train", "val"):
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
                want = _cube_episode(src, _source_episodes(out, split)[i])["visual"]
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
        valid = PM_SEQ
        columns = {
            "observation.state": torch.load(src / "states.pth", weights_only=True),
            "action": torch.load(src / "actions.pth", weights_only=True),
        }
        stored = [PM_SEQ[e] + (2 if e == 0 else 0) for e in range(N_PM)]
    else:
        src = request.getfixturevalue("wall_src")
        out = request.getfixturevalue("wall_v3")  # converted at 0.5 / default seed 42
        ratio, seed = 0.5, 42
        valid = [T_WALL] * N_WALL  # the frame past the states is padding
        columns = {
            "observation.state": torch.load(src / "states.pth", weights_only=True),
            "action": torch.load(src / "actions.pth", weights_only=True),
            "layout.door": torch.load(src / "door_locations.pth", weights_only=True),
            "layout.wall": torch.load(src / "wall_locations.pth", weights_only=True),
        }
        stored = [T_WALL_FRAMES] * N_WALL
        # stock LeRobot reads a shape [1] feature as a scalar column, not a list
        schema = pq.read_schema(out / "train" / "data" / "chunk-000" / "file-000.parquet")
        assert str(schema.field("layout.door").type) == "float"

    n = len(valid)
    want_train, want_val = _split_membership(n, ratio, seed)
    train, val = _source_episodes(out, "train"), _source_episodes(out, "val")
    assert train == want_train  # split_traj_datasets' order, not ascending
    assert val == want_val
    assert not set(train) & set(val)  # no source episode in both splits
    assert set(train) | set(val) == set(range(n))

    for split, episodes in (("train", train), ("val", val)):
        info = json.loads((out / split / "meta" / "info.json").read_text())
        assert info["splits"] == {split: f"0:{len(episodes)}"}  # true for that dataset
        sidecar = json.loads((out / split / "meta" / "jepa_agent.json").read_text())
        assert sidecar["split_rule"] == {
            "ratio": ratio,
            "seed": seed,
            "source_episodes": n,
        }
        reader = LeRobotV3Reader(out / split)
        assert reader.num_episodes == len(episodes)
        assert reader.episode_lengths == [stored[e] for e in episodes]
        assert reader.valid_counts == [valid[e] for e in episodes]
        for name, source in columns.items():
            got = reader.column(name)
            for i, e in enumerate(episodes):
                # valid rows are the source rows; rows past them are zeros
                want = source[e, : valid[e]]  # float64 stays float64, the rest float32
                assert torch.equal(got[i, : valid[e]], want.to(got.dtype)), (name, e)
                assert got.dtype == (
                    torch.float64 if want.dtype == torch.float64 else torch.float32
                )
                assert torch.equal(got[i, valid[e] :], torch.zeros_like(got[i, valid[e] :])), (
                    name,
                    e,
                )
        for i, e in enumerate(episodes):
            want = torch.load(src / "obses" / f"episode_{e:03d}.pth", weights_only=True)
            if kind == "wall":  # stored CHW, like the released wall data
                want = want.permute(0, 2, 3, 1)
            assert torch.equal(reader.frames(i, list(range(stored[e]))), want), e


# -- the env loaders over converted collections ------------------------------------------


def _reference(kind, request):
    """(collection root, factory kwargs, source episode e -> its rows and frames)."""
    if kind == "pusht":
        root, reference = request.getfixturevalue("pusht_src")

        def pusht(split, e):
            r = reference[split]
            return {
                "length": T,
                "state": torch.cat([r["states"][e], r["velocities"][e]], -1),
                "proprio": torch.cat([r["states"][e, :, :2], r["velocities"][e]], -1),
                "action": r["rel_actions"][e] / 100.0,  # the loader's action_scale
                "visual": _decode(root / split / "obses" / f"episode_{e:03d}.mp4", range(T)),
            }

        return request.getfixturevalue("pusht_v3"), load_pusht_slice_train_val, {}, pusht
    if kind == "cube":
        src, out = request.getfixturevalue("cube_data")

        def cube(split, e):
            return {"length": 8, **_cube_episode(src, e)}

        return out, load_ogbench_slice_train_val, {"env_name": "ogbench_cube_single"}, cube
    src, out, factory, extra, frame_name, lengths = {
        "point_maze": ("pm_src", "pm_v3", load_point_maze_slice_train_val, {}, "{:03d}", PM_SEQ),
        "wall": ("wall_src", "wall_v3", load_tworoom_slice_train_val, {}, "{:03d}", None),
        "dmc": (
            "dmc_src",
            "dmc_v3",
            load_dmc_slice_train_val,
            {"env_name": "dmc_reacher_hard"},
            "{:06d}",
            None,
        ),
        "metaworld": (
            "mw_src",
            "mw_v3",
            load_metaworld_slice_train_val,
            {"env_name": "metaworld_reach"},
            "{:03d}",
            MW_SEQ,
        ),
    }[kind]
    src, out = request.getfixturevalue(src), request.getfixturevalue(out)
    states = torch.load(src / "states.pth", weights_only=True)
    actions = torch.load(src / "actions.pth", weights_only=True)
    proprio_file = src / "proprios.pth"
    proprios = torch.load(proprio_file, weights_only=True) if proprio_file.exists() else states

    def frames_kind(split, e):
        visual = torch.load(src / "obses" / f"episode_{frame_name.format(e)}.pth")
        if kind == "wall":  # stored CHW, like the released wall data
            visual = visual.permute(0, 2, 3, 1)
        return {
            "length": lengths[e] if lengths else len(actions[e]),
            # DMC's replay master stays float64; every other loader serves float32
            "state": states[e] if kind == "dmc" else states[e].float(),
            "proprio": proprios[e].float(),
            "action": actions[e],
            "visual": visual,
            "door_location": torch.load(src / "door_locations.pth")[e, 0]
            if kind == "wall"
            else None,
        }

    return out, factory, extra, frames_kind


@pytest.mark.parametrize("kind", ["pusht", "point_maze", "wall", "dmc", "cube", "metaworld"])
def test_loaders(kind, request, caplog):
    """Each env's factory over a converted collection serves its source: the split
    folders as written (never re-split), every episode's valid length, and the
    frames, states, actions and proprio of strided windows bitwise (normalization
    off). With normalization on, both splits share the train split's statistics
    over its valid rows; ``stats_from="train_val"`` reduces over both splits; a
    checkpoint's ``norm_stats`` are adopted as given, with a warning when they
    are not the train split's."""
    root, factory, extra, source = _reference(kind, request)
    common = {"transform": None, "n_rollout": None, "num_hist": 2, "num_pred": 1, **extra}
    _slices, trajs = factory(data_path=str(root), normalize_action=False, **common)
    rows: dict[str, list[Any]] = {"action": [], "proprio": [], "state": []}
    train_rows: dict[str, list[Any]] = {"action": [], "proprio": [], "state": []}
    for key, folder in (("train", "train"), ("valid", "val")):
        dset, episodes = trajs[key], _source_episodes(root, folder)
        assert len(dset) == len(episodes)
        for i, e in enumerate(episodes):
            ref = source(folder, e)
            length = ref["length"]
            assert dset.get_seq_length(i) == length, (key, e)
            idx = list(range(0, length, 2))
            obs, act, state, info = dset.get_frames(i, idx)
            want_visual = ref["visual"][idx].permute(0, 3, 1, 2) / 255.0
            assert torch.equal(obs["visual"], want_visual), (key, e)
            assert torch.equal(obs["proprio"], ref["proprio"][idx]), (key, e)
            assert torch.equal(act, ref["action"][idx]), (key, e)
            assert state.dtype == ref["state"].dtype  # DMC's replay master stays float64
            assert torch.equal(state, ref["state"][idx]), (key, e)
            if ref.get("door_location") is not None:
                assert torch.equal(info["door_location"], ref["door_location"].reshape(()))
            for name in rows:
                rows[name].append(ref[name][:length])
                if key == "train":
                    train_rows[name].append(ref[name][:length])
    _slices, trajs = factory(data_path=str(root), normalize_action=True, **common)
    for name in ("action", "proprio", "state"):
        want = torch.cat(train_rows[name]).double()
        for key in ("train", "valid"):
            assert torch.allclose(getattr(trajs[key], f"{name}_mean").double(), want.mean(0))
            assert torch.allclose(getattr(trajs[key], f"{name}_std").double(), want.std(0))
    # the rule checkpoints from before the convention trained under
    _slices, both = factory(
        data_path=str(root), normalize_action=True, stats_from="train_val", **common
    )
    for name in ("action", "proprio", "state"):
        want = torch.cat(rows[name]).double()
        assert torch.allclose(getattr(both["train"], f"{name}_mean").double(), want.mean(0))
        assert torch.allclose(getattr(both["valid"], f"{name}_std").double(), want.std(0))
    # a checkpoint's statistics are adopted as given, both splits, with a warning
    given = {key: getattr(trajs["train"], key) * 2 + 1 for key in STATS_KEYS}
    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"):
        _slices, adopted = factory(
            data_path=str(root), normalize_action=True, norm_stats=given, **common
        )
    assert any("differs from the training split" in rec.message for rec in caplog.records)
    for key in STATS_KEYS:
        for split in ("train", "valid"):
            assert torch.equal(getattr(adopted[split], key), given[key])
    for split in ("train", "valid"):
        normalized = adopted[split].get_frames(0, [0])[1]
        raw = both[split].actions[0, 0] * both[split].action_std + both[split].action_mean
        assert torch.allclose(normalized[0], (raw - given["action_mean"]) / given["action_std"])
    # a checkpoint's statistics apply with normalization off too (the config is
    # not what decides how a trained model's inputs are scaled), without comparison
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"):
        _slices, raw_cfg = factory(
            data_path=str(root), normalize_action=False, norm_stats=given, **common
        )
    assert not caplog.records
    for key in STATS_KEYS:
        assert torch.equal(getattr(raw_cfg["train"], key), given[key])
    if kind == "point_maze":  # n_rollout keeps the first episodes of each split
        _slices, head = factory(data_path=str(root), **{**common, "n_rollout": 1})
        assert len(head["train"]) == len(head["valid"]) == 1


# -- converter guards ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "mismatched_streams",
        "short_video",
        "missing_episode",
        "extra_episode",
        "empty_split",
        "float_frames",
        "gapped_frames",
        "v3_split_folder",
        "not_v3",
        "dmc_manifest",
        "dims_real",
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
    elif case == "short_video":  # seq_length T + 2 rows, a T-frame video
        src = tmp_path / "train"
        _write_pusht_lowdim(src, n=1, t=T + 2, seed=2)
        _write_episode_video(src / "obses" / "episode_000.mp4", seed=2)
        with pytest.raises(ValueError, match="shorter than its seq_length"):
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
    elif case == "not_v3":  # a legacy layout is named as such, with fetch and convert
        with pytest.raises(
            FileNotFoundError, match=r"legacy DINO-WM layout \(states\.pth\).*ja data fetch"
        ) as e:
            load_point_maze_slice_train_val(
                transform=None, data_path=str(request.getfixturevalue("pm_src"))
            )
        assert "converts a legacy dataset" in str(e.value)
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match=r"no meta/info.json.*ja data fetch"):
            LeRobotV3Reader(empty)
    elif case == "dmc_manifest":  # the collector's manifest must match the task and env
        for manifest, action_repeat, env_name in (
            (_dmc_manifest(), 4, "dmc_reacher_hard"),  # action_repeat drift
            (_dmc_manifest(), 2, "dmc_cartpole_swingup"),  # another task's collection
            ({**_dmc_manifest(), "state_layout": {"qpos": [0, 4]}}, 2, None),
        ):
            with pytest.raises(ValueError):
                check_manifest(manifest, env_name, action_repeat)
    elif case == "dims_real":  # a collection whose declared widths are not the task's
        src = tmp_path / "src"
        shutil.copytree(request.getfixturevalue("mw_src"), src)
        conventions = {"action": "outgoing", "action_dims_real": 3}
        (src / "manifest.json").write_text(json.dumps({"conventions": conventions}))
        convert_frames(src, tmp_path / "v3", split_ratio=0.5, preset="ultrafast")
        spec = SimpleNamespace(state_dim=S_MW, action_dim=4, proprio_dim=4)
        with pytest.raises(ValueError, match="real action dims"):
            load_collection_slice_train_val(spec, None, "metaworld_reach", str(tmp_path / "v3"))
    else:  # a single v3 split folder is not a v3 root; each factory refuses it
        cases: list[tuple[str, Any, dict[str, Any]]] = [
            ("pusht_v3", load_pusht_slice_train_val, {}),
            ("pm_v3", load_point_maze_slice_train_val, {}),
            ("wall_v3", load_tworoom_slice_train_val, {}),
            ("dmc_v3", load_dmc_slice_train_val, {}),
            ("mw_v3", load_metaworld_slice_train_val, {"env_name": "metaworld_reach"}),
        ]
        for fixture, factory, extra in cases:
            train = request.getfixturevalue(fixture) / "train"
            with pytest.raises(ValueError, match="pass its parent"):
                factory(transform=None, data_path=str(train), **extra)
        assert len(PushTDataset(data_path=request.getfixturevalue("pusht_v3") / "train")) == N_TRAJ


# -- float-frame policy --------------------------------------------------------------------


def test_float_frames_round(tmp_path):
    """``round_float=True`` stores the rounded frames bitwise; the written image
    statistics equal stacking the sampled frames (computed running, so the
    frames never sit in memory) to within float64 rounding."""
    src = _float_pm_src(tmp_path / "src")
    out = tmp_path / "out"
    convert_frames(src, out, round_float=True, stats_frame_stride=3)
    split = _split_of(out, 0)
    assert json.loads((out / split / "meta" / "jepa_agent.json").read_text())["round_float"]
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
    assert (cfg.planner.num_samples, cfg.planner.topk, cfg.planner.opt_steps) == (300, 30, 30)
    assert cfg.planner.horizon_env_steps == 25
    assert not cfg.min_start_measures and not cfg.min_mean_measures


def test_collection_loader_passes_window_stride(mw_v3):
    """``window_stride`` reaches both slicers of the shared collection loader."""
    kwargs: dict[str, int] = {"num_hist": 1, "num_pred": 1, "frameskip": 2}
    dense, _ = load_metaworld_slice_train_val(None, "metaworld_reach", str(mw_v3), **kwargs)
    strided, _ = load_metaworld_slice_train_val(
        None, "metaworld_reach", str(mw_v3), window_stride=2, **kwargs
    )
    for key in ("train", "valid"):
        dense_slices = sorted(map(tuple, dense[key].slices.tolist()))
        strided_slices = sorted(map(tuple, strided[key].slices.tolist()))
        assert strided_slices == [s for s in dense_slices if s[1] % 2 == 0]
        assert 0 < len(strided_slices) < len(dense_slices)


@pytest.mark.parametrize("collector", ["dmc", "metaworld"])
def test_collectors_preserve_a_running_writers_staging(collector, monkeypatch, tmp_path):
    from jepa_agent.data.lerobot import converting_path, staging_path
    from jepa_agent.hub import lock_beside

    final = tmp_path / "collection"
    raw, converting = staging_path(final), converting_path(final)
    for folder in (raw, converting):
        folder.mkdir()
        (folder / "episode").write_bytes(b"running episode")

    def assert_locked():
        with pytest.raises(FileExistsError, match="another writer"):
            lock_beside(final)

    env = SimpleNamespace(close=lambda: None)

    def make_env(*args, **kwargs):
        assert_locked()
        return env

    if collector == "dmc":
        module = runpy.run_path(str(Path(__file__).parents[2] / "scripts/collect_dmc.py"))
        collect = module["collect"]
        kwargs = dict(
            output=final,
            env_name="dmc_reacher_hard",
            episodes=2,
            steps=2,
            image_size=2,
            action_repeat=1,
            seed=0,
            workers=1,
            render_backend="egl",
        )
        monkeypatch.setitem(collect.__globals__, "_make_env", make_env)
        monkeypatch.setitem(
            collect.__globals__,
            "_collect_episode",
            lambda e, p, j: (
                j[0],
                np.zeros((2, 4)),
                np.zeros((2, 2)),
            ),
        )
        monkeypatch.setitem(collect.__globals__, "version", lambda name: "test")
        env.env = SimpleNamespace(control_timestep=lambda: 0.02)
    else:
        from jepa_agent.data.envs import metaworld_collect

        collect = metaworld_collect.collect
        kwargs = dict(task="drawer-open-v3", out_dir=str(final), n_episodes=1, max_steps=0)
        monkeypatch.setitem(
            sys.modules,
            "metaworld.policies",
            SimpleNamespace(
                ENV_POLICY_MAP={"drawer-open-v3": lambda: None},
            ),
        )
        monkeypatch.setattr(metaworld_collect, "MetaworldAgentEnv", make_env)
        env.env = SimpleNamespace(
            set_task=lambda task: None,
            reset=lambda: None,
            dt=0.02,
            unwrapped=SimpleNamespace(model=SimpleNamespace(nq=1, nv=1)),
        )
        env._tasks = [None]
        env._mw_obs = lambda: np.zeros(39)
        env._frame = lambda: np.zeros((2, 2, 3), dtype=np.uint8)
        env._task = SimpleNamespace(
            build_state=lambda *args: np.zeros(50), native_success=lambda *args: 0.0
        )
        env.action_dim = 4

    def conversion(*args, **kwargs):
        assert_locked()
        raise RuntimeError("conversion failed")

    monkeypatch.setitem(collect.__globals__, "convert_staged", conversion)
    held = lock_beside(final)
    try:
        with pytest.raises(FileExistsError, match="another writer"):
            collect(**kwargs)
        for folder in (raw, converting):
            assert (folder / "episode").read_bytes() == b"running episode"
    finally:
        os.close(held)

    with pytest.raises(RuntimeError, match="conversion failed"):
        collect(**kwargs)
    os.close(lock_beside(final))  # conversion failure releases the collector's lock
