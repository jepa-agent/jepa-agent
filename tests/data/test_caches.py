"""Frame caches and feature caches over tiny point-maze, two-room, PushT, DM Control and
two-split collections:
a frame cache holds exactly the decoded frames, a feature cache the frozen backbone's tokens of
the frames a dataset serves, alone or beside them; the encoder maps the features to what it
computes from frames; and both caches are refused when they no longer match the split or the
run."""

import errno
import fcntl
import json
import logging
import os
import pickle
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    import torchcodec  # noqa: F401  (loads FFmpeg shared libraries at import)
except Exception:  # RuntimeError when FFmpeg is missing, not just ImportError
    pytest.skip("torchcodec/FFmpeg unavailable", allow_module_level=True)
pytest.importorskip("pyarrow.parquet")

from omegaconf import OmegaConf  # noqa: E402
from torch import nn  # noqa: E402

from jepa_agent.data import cache_io  # noqa: E402
from jepa_agent.data.cache_io import NpyRows, NpyWriter, building, episode_rows  # noqa: E402
from jepa_agent.data.collection import (  # noqa: E402
    CollectionDataset,
    CollectionWriter,
    Episode,
    load_collection_slice_train_val,
)
from jepa_agent.data.envs.dmc import load_dmc_slice_train_val  # noqa: E402
from jepa_agent.data.envs.point_maze import load_point_maze_slice_train_val  # noqa: E402
from jepa_agent.data.envs.pusht import load_pusht_slice_train_val  # noqa: E402
from jepa_agent.data.envs.tworoom import load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.data.feature_cache import (  # noqa: E402
    FeatureCache,
    cache_identity,
    check_feature_caches,
    check_feature_meta,
    feature_cache_dir,
    write_feature_cache,
)
from jepa_agent.data.frame_cache import FrameCache, frame_cache_dir, write_frame_cache  # noqa: E402
from jepa_agent.data.lerobot import (  # noqa: E402
    LeRobotV3Reader,
    convert_frames,
    convert_mp4,
    replace_dir,
)
from jepa_agent.data.transforms import default_transform  # noqa: E402
from jepa_agent.data.visual_obs import finish_frames, require_frames  # noqa: E402
from jepa_agent.hub import lock_beside  # noqa: E402
from jepa_agent.models.base import FROZEN_FEATURES, Encoder  # noqa: E402
from jepa_agent.models.encoders.concat import ConcatEncoder  # noqa: E402
from jepa_agent.models.encoders.dino import DinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.dino_projected import ProjectedDinoV2Encoder  # noqa: E402
from jepa_agent.models.encoders.projectors import ChannelProjector  # noqa: E402
from jepa_agent.training.train_jepa_wm import Trainer  # noqa: E402

N, T, H = 4, 9, 16
SEQ = [9, 7, 9, 6]
IMG = 32  # model input: a 2x2 patch grid (IMG // 16) of 14 px patches
WIDTH = 6
TRANSFORM = {"_target_": "jepa_agent.data.transforms.default_transform", "img_size": IMG}


class FrameBackbone(nn.Module):
    """Stands in for the torch.hub DINOv2 model: patch tokens that depend on the frame (a
    frozen linear map of each patch's channel means) and their mean as the CLS token."""

    num_features = WIDTH
    patch_size = 14

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, WIDTH)

    def forward_features(self, x):
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p).mean(dim=(-2, -1))  # (n, 3, gh, gw)
        tokens = self.proj(patches.flatten(2).transpose(1, 2))  # (n, gh * gw, WIDTH)
        return {"x_norm_patchtokens": tokens, "x_norm_clstoken": tokens.mean(1)}


@pytest.fixture(autouse=True)
def frame_backbone(monkeypatch):
    torch.manual_seed(0)
    backbone = FrameBackbone()
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: backbone)


def dino(feature_key="x_norm_patchtokens"):
    return DinoV2Encoder(name="toy", feature_key=feature_key, image_size=IMG)


def projected():
    conv = {"kernel_size": 1, "stride": 1, "padding": 0, "in_dim": WIDTH, "out_dim": 3}
    projector = ChannelProjector(in_dim=WIDTH, out_dim=3, conv_layers=[conv])
    return ProjectedDinoV2Encoder(name="toy", projector=projector, image_size=IMG)


class Collection(NamedTuple):
    root: Path
    loader: Callable[..., Any]

    def load(self, **kwargs: Any) -> Any:
        np.random.seed(0)  # noqa: NPY002 -- the slicer permutes its windows with the global RNG
        kwargs.setdefault("n_rollout", None)
        kwargs.setdefault("data_path", str(self.root))
        return self.loader(
            default_transform(IMG),
            num_hist=2,
            num_pred=1,
            frameskip=2,
            **kwargs,
        )


def point_maze_source(src: Path, g: Any) -> None:
    """Point-maze layout: per-episode lengths, HWC frames."""
    (src / "obses").mkdir()
    torch.save(torch.randn(N, T, 4, generator=g).double(), src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.tensor(SEQ), src / "seq_lengths.pth")
    for e, n in enumerate(SEQ):
        frames = torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


def tworoom_source(src: Path, g: Any) -> None:
    """Two-room layout: no lengths, CHW frames, one frame more than states and actions."""
    (src / "obses").mkdir()
    torch.save(torch.rand(N, T, 2, generator=g) + 30, src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 20, src / "door_locations.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 40, src / "wall_locations.pth")
    for e in range(N):
        frames = torch.randint(0, 256, (T + 1, 3, H, H), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


def pusht_source(src: Path, g: Any) -> None:
    """PushT layout: a folder per split, an mp4 per episode, the second two frames shorter
    than its video."""
    iio = pytest.importorskip("imageio.v3")
    for split in ("train", "val"):
        d = src / split
        (d / "obses").mkdir(parents=True)
        torch.save(torch.randn(2, T, 5, generator=g), d / "states.pth")
        for name in ("rel_actions", "abs_actions", "velocities"):
            torch.save(torch.randn(2, T, 2, generator=g) * 0.2, d / f"{name}.pth")
        (d / "seq_lengths.pkl").write_bytes(pickle.dumps([T, T - 2]))
        (d / "shapes.pkl").write_bytes(pickle.dumps(["T", "L"]))
        for e in range(2):
            frames = torch.randint(0, 256, (T, H, H, 3), dtype=torch.uint8, generator=g)
            iio.imwrite(
                d / "obses" / f"episode_{e:03d}.mp4",
                frames.numpy(),
                fps=10,
                codec="libx264",
                output_params=["-crf", "10"],
            )


def dmc_source(src: Path, g: Any) -> None:
    """The DM Control collector's layout: a float64 replay master and its manifest."""
    (src / "obses").mkdir()
    from jepa_agent.envs.dmc.spec import get_task_spec

    spec = get_task_spec("dmc_reacher_hard")
    torch.save(
        torch.randn(N, T, spec.state_dim, dtype=torch.float64, generator=g), src / "states.pth"
    )
    torch.save(torch.rand(N, T, spec.action_dim, generator=g) * 2 - 1, src / "actions.pth")
    torch.save(torch.tensor(SEQ), src / "seq_lengths.pth")
    for e, n in enumerate(SEQ):
        frames = torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:06d}.pth")
    manifest = {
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
        },
    }
    (src / "manifest.json").write_text(json.dumps(manifest))


def frames_kind(src: Path, out: Path) -> None:
    convert_frames(src, out, fps=10, task="reach", robot_type="sim", split_ratio=0.5)


def mp4_kind(src: Path, out: Path) -> None:
    convert_mp4(src, out, task="push the T block", robot_type="pusht_sim")


SOURCES: dict[str, tuple[Callable[..., None], Callable[[Path, Path], None], Callable[..., Any]]] = {
    "point_maze": (point_maze_source, frames_kind, load_point_maze_slice_train_val),
    "tworoom": (tworoom_source, frames_kind, load_tworoom_slice_train_val),
    "pusht": (pusht_source, mp4_kind, load_pusht_slice_train_val),
    "dmc": (dmc_source, frames_kind, load_dmc_slice_train_val),
}


@pytest.fixture(scope="module", params=sorted(SOURCES))
def collection(request, tmp_path_factory) -> Collection:
    """A collection in LeRobot v3.0 (train and val), with a frame cache and two feature
    caches beside each split, built from its loader's datasets: ``toy``, a shard per row,
    so a read spans shards, and ``toy_shard``, one shard."""
    write_source, convert, loader = SOURCES[request.param]
    src = tmp_path_factory.mktemp("src")
    write_source(src, torch.Generator().manual_seed(3))
    out = tmp_path_factory.mktemp("v3") / "v3"
    convert(src, out)
    c = Collection(out, loader)
    torch.manual_seed(0)
    hub = FrameBackbone()
    torch.hub.load, saved = (lambda *a, **k: hub), torch.hub.load  # module scope: no monkeypatch
    try:
        _, trajs = c.load()
        for dset in trajs.values():
            reader = dset.readers[0]
            write_frame_cache(reader)
            for name, shard_bytes in (("toy", 1), ("toy_shard", 4e9)):
                write_feature_cache(
                    dset,
                    reader,
                    dino(),
                    feature_cache_dir(reader.root, name),
                    meta={"transform": TRANSFORM, "mixed_precision": "no"},
                    device="cpu",
                    num_workers=0,
                    shard_bytes=shard_bytes,
                )
    finally:
        torch.hub.load = saved
    return c


# -- frame caches ---------------------------------------------------------------------


def test_the_frame_cache_holds_exactly_the_decoded_frames(collection):
    for split in ("train", "val"):
        decoded, cached = (
            LeRobotV3Reader(collection.root / split),
            LeRobotV3Reader(collection.root / split),
        )
        cached.attach_frame_cache()
        for episode, n in enumerate(decoded.episode_lengths):
            every = list(range(n))
            assert torch.equal(cached.frames(episode, every), decoded.frames(episode, every))
            picked = [n - 1, 0, n // 2]  # any order, as a window reader asks
            assert torch.equal(cached.frames(episode, picked), decoded.frames(episode, picked))
    meta = json.loads((frame_cache_dir(collection.root / "train") / "meta.json").read_text())
    assert meta["shape"] == [H, H, 3] and meta["dtype"] == "uint8" and meta["videos"]
    assert meta["rows"] == sum(LeRobotV3Reader(collection.root / "train").episode_lengths)
    assert meta["decoder"]["torchcodec"] and meta["decoder"]["ffmpeg"]


def test_a_dataset_on_the_frame_cache_serves_the_same_windows(collection):
    (plain, _), (cached, trajs) = collection.load(), collection.load(frame_cache=True)
    assert trajs["train"].readers[0].frame_cache is not None
    for split in ("train", "valid"):
        assert len(plain[split]) == len(cached[split])
        for i in range(len(plain[split])):
            (obs_a, act_a, st_a), (obs_b, act_b, st_b) = plain[split][i], cached[split][i]
            assert obs_a.keys() == obs_b.keys() == {"visual", "proprio"}
            for k in obs_a:
                assert torch.equal(obs_a[k], obs_b[k])
            assert torch.equal(act_a, act_b) and torch.equal(st_a, st_b)


def test_raw_uint8_frames_finish_to_the_frames_a_dataset_serves(collection):
    _, trajs = collection.load(frame_cache=True)
    dset = trajs["train"]
    n = dset.get_seq_length(0)
    want = dset.load_visual_frames(0, range(n))
    dset.frames_uint8 = True
    raw = dset.load_visual_frames(0, range(n))
    assert raw.dtype == torch.uint8 and raw.shape[:2] == want.shape[:2]  # resized when finished
    assert torch.equal(finish_frames(raw[None], dset.transform)[0], want)


def test_a_frame_cache_pickles_without_its_descriptor_and_refuses_other_episodes(collection):
    reader = LeRobotV3Reader(collection.root / "train")
    cache = FrameCache.open(reader.root, reader.episode_lengths, reader.episode_fingerprint())
    first = cache.rows(0, [0])
    clone = pickle.loads(pickle.dumps(cache))  # into a data-loader worker
    assert clone._frames._fd is None and torch.equal(clone.rows(0, [0]), first)
    with pytest.raises(ValueError, match="other episodes"):
        FrameCache.open(reader.root, [1, 2], reader.episode_fingerprint())
    with pytest.raises(ValueError, match="other episodes"):  # same lengths, other episodes
        FrameCache.open(reader.root, reader.episode_lengths, "0" * 64)


# -- feature caches --------------------------------------------------------------------


def test_the_feature_cache_holds_the_backbone_tokens_of_the_served_frames(collection):
    _, trajs = collection.load()
    enc = dino()
    for split, name in (("train", "train"), ("valid", "val")):
        dset = trajs[split]
        reader = LeRobotV3Reader(collection.root / name)
        cache = FeatureCache.open(
            reader.root, "toy", reader.valid_counts, reader.episode_fingerprint()
        )
        assert len(cache.meta["shards"]) == sum(reader.valid_counts)  # a shard per row
        for e in range(len(dset)):
            frames = list(range(dset.get_seq_length(e)))
            with torch.no_grad():
                want = enc.frozen_features(dset.load_visual_frames(e, frames)[None])[0]
            got = cache.rows(e, frames[::-1])
            assert got.dtype == torch.float16 and got.shape == want.shape
            torch.testing.assert_close(got.float(), want.flip(0), atol=2e-3, rtol=2e-3)
    meta = json.loads(
        (feature_cache_dir(collection.root / "train", "toy") / "meta.json").read_text()
    )
    assert meta["encoder"] == enc.cache_identity() and meta["transform"] == TRANSFORM
    assert meta["shape"] == [4, WIDTH]  # one row, as a frame cache records it
    assert meta["rows"] == sum(LeRobotV3Reader(collection.root / "train").valid_counts)


def assert_same_items(plain: Any, cached: Any) -> None:
    """Every item of ``cached`` (reading frozen features) holds the backbone's tokens of the frames
    the same item of ``plain`` holds, with the same proprio, actions and states: windows
    (slicer, frameskip) and whole episodes alike."""
    enc = dino()
    assert len(plain) == len(cached) > 0
    for i in range(len(plain)):
        a, b = plain[i], cached[i]
        obs_a, obs_b = a[0], b[0]
        assert obs_a.keys() == {"visual", "proprio"} and obs_b.keys() == {
            FROZEN_FEATURES,
            "proprio",
        }
        with torch.no_grad():
            want = enc.frozen_features(obs_a["visual"][None])[0]
        torch.testing.assert_close(obs_b[FROZEN_FEATURES].float(), want, atol=2e-3, rtol=2e-3)
        for x, y in zip(a[1:3], b[1:3], strict=True):  # actions, states
            assert torch.equal(x, y)
        assert torch.equal(obs_a["proprio"], obs_b["proprio"])


@pytest.mark.parametrize("name", ["toy", "toy_shard"], ids=["shard_per_episode", "one_shard"])
def test_a_dataset_on_features_serves_the_tokens_of_its_own_frames(collection, name):
    (plain, plain_trajs), (cached, trajs) = collection.load(), collection.load(frozen_features=name)
    meta = trajs["valid"].feature_metas[0]
    assert meta["encoder"] == dino().cache_identity() and meta["split"] == "val"
    rows = sum(trajs["valid"].readers[0].valid_counts)
    assert len(meta["shards"]) == (1 if name == "toy_shard" else rows)
    assert "source" not in meta  # no machine paths in a cache meant for the Hub
    for split in ("train", "valid"):
        assert_same_items(plain[split], cached[split])  # every window
        assert_same_items(plain_trajs[split], trajs[split])  # every whole episode


def test_a_subset_of_episodes_reads_its_rows_of_the_full_split_cache(collection):
    (plain, plain_trajs), (cached, trajs) = (
        collection.load(n_rollout=1),
        collection.load(n_rollout=1, frozen_features="toy"),
    )
    assert len(trajs["train"]) == 1 < trajs["train"].readers[0].num_episodes
    assert_same_items(plain["train"], cached["train"])
    assert_same_items(plain_trajs["train"], trajs["train"])


def test_a_frame_outside_its_episode_is_refused(collection):
    reader = LeRobotV3Reader(collection.root / "train")
    reader.attach_frame_cache()
    reader.attach_feature_cache("toy")
    # the frame cache holds every row of an episode, the feature cache its valid rows (a
    # two-room episode has one frame more than valid rows)
    for cache, n in (
        (reader.frame_cache, reader.episode_lengths[0]),
        (reader.feature_cache, reader.valid_counts[0]),
    ):
        cache.rows(0, [n - 1])  # the last row of episode 0 ...
        with pytest.raises(IndexError, match="outside an episode"):
            cache.rows(0, [n])  # ... and one past it, which is episode 1's first row
        with pytest.raises(IndexError, match="outside an episode"):
            cache.rows(1, [-1])


@pytest.mark.parametrize("make", [dino, projected], ids=["dino", "dino_channel"])
def test_the_encoder_maps_cached_tokens_to_what_it_computes_from_frames(collection, make):
    (plain, _), (cached, _) = collection.load(), collection.load(frozen_features="toy")
    enc = ConcatEncoder({"visual": make()})
    batch = [plain["train"][i][0] for i in range(4)], [cached["train"][i][0] for i in range(4)]
    frames, features = ({k: torch.stack([o[k] for o in b]) for k in b[0]} for b in batch)
    with torch.no_grad():
        torch.testing.assert_close(enc(features), enc(frames), atol=5e-3, rtol=5e-3)


def test_a_backbone_without_a_cache_path_or_with_another_identity_is_refused(
    collection, monkeypatch
):
    reader = LeRobotV3Reader(collection.root / "train")
    fingerprint = reader.episode_fingerprint()
    meta = FeatureCache.open(reader.root, "toy", reader.valid_counts, fingerprint).meta
    check_feature_meta(
        meta, identity=projected().cache_identity(), transform=TRANSFORM
    )  # same backbone
    with pytest.raises(ValueError, match="encoder differs"):
        check_feature_meta(
            meta, identity=dino("x_norm_clstoken").cache_identity(), transform=TRANSFORM
        )
    with pytest.raises(ValueError, match="transform differs"):
        check_feature_meta(
            meta, identity=dino().cache_identity(), transform={**TRANSFORM, "img_size": 64}
        )
    with pytest.raises(ValueError, match="no frozen part"):
        check_feature_meta(meta, identity=cache_identity(nn.Linear(2, 2)), transform=TRANSFORM)
    torch.manual_seed(1)  # the same backbone name under other weights
    other = FrameBackbone()
    with monkeypatch.context() as m:
        m.setattr(torch.hub, "load", lambda *args, **kwargs: other)
        retrained = dino()
    assert retrained.cache_identity()["weights_sha256"] != dino().cache_identity()["weights_sha256"]
    with pytest.raises(ValueError, match="encoder differs"):
        check_feature_meta(meta, identity=retrained.cache_identity(), transform=TRANSFORM)
    with pytest.raises(ValueError, match="no frozen part"):
        ConcatEncoder({"visual": _Scratch()})({FROZEN_FEATURES: torch.zeros(1, 1, 4, WIDTH)})
    with pytest.raises(ValueError, match="other episodes"):
        FeatureCache.open(reader.root, "toy", [1, 2], fingerprint)
    with pytest.raises(ValueError, match="other episodes"):  # same lengths, other episodes
        FeatureCache.open(reader.root, "toy", reader.valid_counts, "0" * 64)


class _Scratch(Encoder):
    """A trainable encoder: no frozen part, so nothing of it can be cached."""

    emb_dim = WIDTH
    num_tokens = 4

    def forward(self, x):
        raise AssertionError("not reached")


def test_a_run_on_features_checks_the_cache_and_needs_frames_for_a_decoder(collection):
    _, trajs = collection.load(frozen_features="toy")
    trainer: Any = SimpleNamespace(train_traj_dset=trajs["train"], val_traj_dset=trajs["valid"])
    cfg = OmegaConf.create({"dataset": {"transform": TRANSFORM}})
    encoder = ConcatEncoder({"visual": projected()})
    model: Any = SimpleNamespace(encoder=encoder, heads={})
    Trainer._check_feature_cache(trainer, cfg, model)
    with_decoder: Any = SimpleNamespace(encoder=encoder, heads={"decoder": None})
    with pytest.raises(ValueError, match="decoder head reconstructs frames"):
        Trainer._check_feature_cache(trainer, cfg, with_decoder)
    _, both = collection.load(frozen_features="toy", frame_cache=True)
    with_frames: Any = SimpleNamespace(train_traj_dset=both["train"], val_traj_dset=both["valid"])
    Trainer._check_feature_cache(with_frames, cfg, with_decoder)  # frames there: allowed
    with pytest.raises(ValueError, match="transform differs"):
        no_transform = OmegaConf.create({"dataset": {"transform": None}})
        Trainer._check_feature_cache(trainer, no_transform, model)
    # every split is checked: a validation cache built with another transform is refused
    val_meta = trajs["valid"].readers[0].feature_cache.meta
    trajs["valid"].readers[0].feature_cache.meta = {**val_meta, "transform": None}
    try:
        with pytest.raises(ValueError, match="transform differs"):
            Trainer._check_feature_cache(trainer, cfg, model)
    finally:
        trajs["valid"].readers[0].feature_cache.meta = val_meta


def test_a_feature_cache_is_built_from_whole_splits_only(collection, tmp_path):
    _, trajs = collection.loader(
        default_transform(IMG), n_rollout=1, data_path=str(collection.root), num_pred=1
    )
    dset = trajs["train"]
    with pytest.raises(ValueError, match="whole split"):
        write_feature_cache(dset, dset.readers[0], dino(), tmp_path / "toy", meta={}, device="cpu")


# -- a collection over several splits ---------------------------------------------------


@dataclass(frozen=True)
class Spec:
    state_dim: int = 3
    action_dim: int = 2
    proprio_dim: int = 2


def test_a_collection_over_two_splits_maps_each_item_to_its_split(tmp_path):
    """Items of a CollectionDataset over the splits ``a`` then ``b`` come from both
    splits' caches, each at its own episode numbering; a cache built for each split
    through the dataset holds that split's episodes in order."""
    g = torch.Generator().manual_seed(5)

    def episodes(lengths):
        for n in lengths:
            actions = torch.rand(n, 2, generator=g) - 0.5
            actions[-1] = 0  # the last real step carries no outgoing action
            yield Episode(
                states=torch.randn(n, 3, generator=g),
                actions=actions,
                rewards=torch.zeros(n),
                frames=torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g),
                proprio=torch.randn(n, 2, generator=g),
            )

    root = tmp_path / "toy"
    writer = CollectionWriter(Spec(), "toy", root)
    for split, lengths in (("a", [7, 9, 6]), ("b", [8, 7]), ("c", [9])):
        writer.add_split(split, episodes(lengths), {"path": split})
    writer.write("toy")

    def load(**kwargs):
        np.random.seed(0)  # noqa: NPY002 -- the slicer permutes its windows with the global RNG
        return load_collection_slice_train_val(
            Spec(),
            default_transform(IMG),
            "toy",
            str(root),
            train_splits=("a", "b"),
            val_splits=("c",),
            num_hist=2,
            num_pred=1,
            frameskip=2,
            **kwargs,
        )

    _, trajs = load()
    for dset in trajs.values():
        for reader in dset.readers:  # split b's episodes are items 3-4 of the train side
            write_feature_cache(
                dset,
                reader,
                dino(),
                feature_cache_dir(reader.root, "toy"),
                meta={},
                device="cpu",
                num_workers=0,
                shard_bytes=1,
            )
    (plain, plain_trajs), (cached, trajs) = load(), load(frozen_features="toy")
    assert [r.root.name for r in trajs["train"].readers] == ["a", "b"]
    for split in ("train", "valid"):
        assert_same_items(plain[split], cached[split])
        assert_same_items(plain_trajs[split], trajs[split])


# -- building ---------------------------------------------------------------------------


class _Failing(DinoV2Encoder):
    """A backbone that encodes the first ``ok`` frames' batches, then gives ``bad``."""

    def __init__(self, ok: int, bad: Any) -> None:
        super().__init__(name="toy", feature_key="x_norm_patchtokens", image_size=IMG)
        self.calls, self.ok, self.bad = 0, ok, bad

    def frozen_features(self, x):
        self.calls += 1
        z = super().frozen_features(x)
        if self.calls <= self.ok:
            return z
        if isinstance(self.bad, Exception):
            raise self.bad
        return z * self.bad  # nan or inf


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_non_finite_features_fail_the_build(collection, tmp_path, bad):
    _, trajs = collection.load()
    dset = trajs["train"]
    with pytest.raises(ValueError, match="non-finite"):
        write_feature_cache(
            dset,
            dset.readers[0],
            _Failing(1, bad),
            tmp_path / "toy",
            meta={},
            device="cpu",
            num_workers=0,
        )
    # no cache and no temporary directory; only the (released) lock file stays
    assert [p.name for p in tmp_path.iterdir()] == [".toy.lock"]


def test_a_failed_rebuild_keeps_the_old_cache_and_a_second_build_is_locked_out(collection):
    _, trajs = collection.load()
    dset = trajs["train"]
    out = feature_cache_dir(dset.readers[0].root, "toy")
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(RuntimeError, match="boom"):
        write_feature_cache(
            dset,
            dset.readers[0],
            _Failing(1, RuntimeError("boom")),
            out,
            meta={},
            device="cpu",
            num_workers=0,
            overwrite=True,
        )
    assert sorted(p.name for p in out.iterdir()) == before  # the old cache, untouched
    # no temporary directory left; the lock files of the finished builds stay, unheld
    assert [p.name for p in out.parent.iterdir() if ".tmp-" in p.name or ".old-" in p.name] == []
    lock = out.with_name(".toy.lock")
    assert lock.exists()  # a stale lock file: no process holds it, so it blocks nothing
    holder = subprocess.Popen(  # another process building this cache, holding its lock
        [sys.executable, "-c", HOLD_LOCK, str(lock)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        with pytest.raises(FileExistsError, match="another writer"):
            write_feature_cache(dset, dset.readers[0], dino(), out, meta={}, overwrite=True)
    finally:
        holder.kill()
        holder.wait()
    # the holder is gone (killed, as a preempted job would be): the next build proceeds
    with building(out, overwrite=True) as tmp:
        assert tmp is not None
        shutil.copytree(out, tmp, dirs_exist_ok=True)


HOLD_LOCK = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(60)
"""


def test_a_failed_swap_puts_the_old_cache_back(tmp_path, monkeypatch):
    out, new = tmp_path / "cache", tmp_path / "new"
    out.mkdir()
    (out / "meta.json").write_text("old")
    new.mkdir()
    (new / "meta.json").write_text("new")
    real = Path.rename

    def rename(self, target):
        if self == new:
            raise OSError("rename failed")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="rename failed"):
        replace_dir(new, out)
    assert (out / "meta.json").read_text() == "old"  # restored at its path
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "new"]  # no stray old copy


def test_caches_are_hidden_from_the_collection_and_refused_after_a_re_render(collection, tmp_path):
    from jepa_agent.hub import _listed_files

    listed = [p.as_posix() for p in _listed_files(collection.root)]
    assert listed and not [p for p in listed if "frames" in p or "frozen" in p or ".tmp" in p]
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    LeRobotV3Reader(copy / "train").attach_frame_cache()  # a copy keeps its caches valid
    video = copy / "train" / LeRobotV3Reader(copy / "train").video_files()[0]
    info = copy / "train" / "meta" / "info.json"  # the frame rate corrected in place
    fixed = json.loads(info.read_text())
    fixed["fps"] = int(fixed["fps"]) + 1
    original = info.read_text()
    info.write_text(json.dumps(fixed))
    with pytest.raises(ValueError, match="other episodes"):
        LeRobotV3Reader(copy / "train").attach_frame_cache()
    info.write_text(original)
    size = video.stat().st_size
    with open(video, "r+b") as f:  # re-rendered in place: same episodes and file size,
        head = f.read(64)  # other bytes in the container header
        f.seek(0)
        f.write(bytes(255 - b for b in head))
    assert video.stat().st_size == size
    reader = LeRobotV3Reader(copy / "train")
    with pytest.raises(ValueError, match="other episodes"):
        reader.attach_frame_cache()
    with pytest.raises(ValueError, match="other episodes"):
        reader.attach_feature_cache("toy")


def test_trainers_that_need_frames_refuse_features_without_frames(collection):
    (_, frames), (_, features) = collection.load(), collection.load(frozen_features="toy")
    _, both = collection.load(frozen_features="toy", frame_cache=True)
    reason = "the probe reconstructs frames"
    require_frames(frames.values(), reason)  # frames pass ...
    require_frames(both.values(), reason)  # ... and so do features with frames
    with pytest.raises(ValueError, match="reconstructs frames, but the dataset serves frozen"):
        require_frames(features.values(), reason)
    # a reader of frames that cannot use frozen features refuses them even beside frames
    require_frames(frames.values(), "the encoder reads frames", features=False)
    for dsets in (both, features):
        with pytest.raises(ValueError, match="reads frames and no frozen features"):
            require_frames(dsets.values(), "the encoder reads frames", features=False)


def test_features_with_a_frame_cache_serve_both_keys(collection):
    """With a feature cache and a frame cache, every item carries the frames it would
    without caches and the frozen features of those frames."""
    (plain, plain_trajs), (_, features_trajs) = (
        collection.load(),
        collection.load(frozen_features="toy"),
    )
    (both, both_trajs) = collection.load(frozen_features="toy", frame_cache=True)
    assert not features_trajs["train"].serves_frames and both_trajs["train"].serves_frames
    for a, b in ((plain["train"], both["train"]), (plain_trajs["valid"], both_trajs["valid"])):
        for i in range(len(a)):
            obs_a, obs_b = a[i][0], b[i][0]
            assert obs_b.keys() == {"visual", FROZEN_FEATURES, "proprio"}
            assert torch.equal(obs_a["visual"], obs_b["visual"])
            with torch.no_grad():
                want = dino().frozen_features(obs_a["visual"][None])[0]
            torch.testing.assert_close(obs_b[FROZEN_FEATURES].float(), want, atol=2e-3, rtol=2e-3)


def test_a_cpu_build_records_the_precision_it_ran_at(collection, tmp_path):
    _, trajs = collection.load()
    dset = trajs["valid"]
    out = write_feature_cache(
        dset,
        dset.readers[0],
        dino(),
        tmp_path / "toy",
        meta={"mixed_precision": "bf16"},
        device="cpu",
        num_workers=0,
        autocast_dtype=torch.bfloat16,
    )
    assert out is not None
    meta = json.loads((out / "meta.json").read_text())
    assert meta["mixed_precision"] == "no" and "autocast" not in meta  # float32 on CPU


def test_the_decoder_probe_check_refuses_a_cache_of_another_backbone(collection, monkeypatch):
    _, trajs = collection.load(frozen_features="toy", frame_cache=True)
    cfg = OmegaConf.create({"dataset": {"transform": TRANSFORM}, "training": {}})
    encoder = ConcatEncoder({"visual": projected()})
    assert len(check_feature_caches(trajs.values(), cfg, encoder)) == 2  # train and val
    torch.manual_seed(1)
    other = FrameBackbone()
    with monkeypatch.context() as m:
        m.setattr(torch.hub, "load", lambda *args, **kwargs: other)
        retrained = ConcatEncoder({"visual": projected()})
    with pytest.raises(ValueError, match="encoder differs"):
        check_feature_caches(trajs.values(), cfg, retrained)


@pytest.mark.parametrize("shard_rows", [1, 3])
def test_a_build_in_chunks_and_shards_of_rows_matches_one_of_whole_episodes(collection, shard_rows):
    """Chunks of two frames, written into shards of ``shard_rows`` rows that split
    episodes: every read, within a shard or across shards, matches the one-shard cache, and
    progress is reported in frames, through to the last."""
    _, trajs = collection.load()
    dset = trajs["train"]
    reader = dset.readers[0]
    name = f"toy_chunk2_rows{shard_rows}"
    messages: list[str] = []
    write_feature_cache(
        dset,
        reader,
        dino(),
        feature_cache_dir(reader.root, name),
        meta={},
        device="cpu",
        num_workers=0,
        batch_frames=2,
        shard_bytes=shard_rows * 4 * WIDTH * 2,  # float16 (4, WIDTH) rows
        overwrite=True,
        progress=messages.append,
    )
    total = sum(reader.valid_counts)
    assert messages[-1] == f"{total}/{total} frames"
    fingerprint = reader.episode_fingerprint()
    whole = FeatureCache.open(reader.root, "toy_shard", reader.valid_counts, fingerprint)
    chunked = FeatureCache.open(reader.root, name, reader.valid_counts, fingerprint)
    shards = chunked.meta["shards"]
    assert [s["rows"] for s in shards[:-1]] == [shard_rows] * (len(shards) - 1)
    if shard_rows > 1:  # some shard starts inside an episode
        assert set(chunked.shard_starts.tolist()) - set(chunked.offsets.tolist())
    for e, n in enumerate(reader.valid_counts):
        every = list(range(n))
        assert torch.equal(chunked.rows(e, every), whole.rows(e, every))
        picked = [n - 1, 0, n // 2]
        assert torch.equal(chunked.rows(e, picked), whole.rows(e, picked))


def test_a_cache_whose_shards_do_not_tile_its_rows_is_refused(collection, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    reader = LeRobotV3Reader(copy / "train")
    meta_path = feature_cache_dir(copy / "train", "toy") / "meta.json"
    meta = json.loads(meta_path.read_text())
    for broken in (
        {**meta, "shards": meta["shards"][1:]},  # rows 0.. missing
        {**meta, "shards": meta["shards"][:-1]},  # the last rows missing
        {**meta, "shards": [meta["shards"][1], meta["shards"][0], *meta["shards"][2:]]},
    ):
        meta_path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="not rows 0 to"):
            FeatureCache.open(reader.root, "toy", reader.valid_counts, reader.episode_fingerprint())


def test_features_are_encoded_from_raw_frames_finished_as_a_dataset_finishes_them(collection):
    """Loader workers serve uint8 frames and the build finishes them on the encoder's
    device: the features equal those of the frames a dataset serves finished, bit for bit
    (on one device)."""
    from jepa_agent.data.feature_cache import _Chunks

    _, trajs = collection.load()
    dset = trajs["train"]
    reader = dset.readers[0]
    assert _Chunks(dset, reader, 4)[0].dtype == torch.uint8
    cache = FeatureCache.open(
        reader.root, "toy_shard", reader.valid_counts, reader.episode_fingerprint()
    )
    enc = dino().eval()
    for e, n in enumerate(reader.valid_counts):
        with torch.inference_mode():
            want = enc.frozen_features(dset.load_visual_frames(e, range(n))[None])[0]
        assert torch.equal(cache.rows(e, list(range(n))), want.float().half())


def test_a_cache_rebuilt_while_in_use_is_not_read_further(collection, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    _, trajs = collection.loader(
        default_transform(IMG),
        n_rollout=None,
        data_path=str(copy),
        num_pred=1,
        frozen_features="toy",
        frame_cache=True,
    )
    dset = trajs["train"]
    reader = dset.readers[0]
    reader.feature_cache.rows(0, [0])  # episode 0's shard is open; the others are not yet
    unread = LeRobotV3Reader(copy / "train")
    unread.attach_frame_cache()  # validated, its one file not opened yet
    write_feature_cache(  # rebuilt meanwhile
        dset,
        reader,
        dino(),
        feature_cache_dir(reader.root, "toy"),
        meta={},
        device="cpu",
        num_workers=0,
        shard_bytes=1,
        overwrite=True,
    )
    write_frame_cache(reader, overwrite=True)
    reader.feature_cache.rows(0, [0])  # the open shard: still the old build's, whole
    with pytest.raises(RuntimeError, match="rebuilt while in use"):
        reader.feature_cache.rows(1, [0])
    with pytest.raises(RuntimeError, match="rebuilt while in use"):
        unread.frame_cache.rows(0, [0])


def load_build_cache() -> Any:
    """``scripts/build_cache.py`` as a module (scripts are not a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_cache", Path(__file__).parents[2] / "scripts" / "build_cache.py"
    )
    assert spec is not None and spec.loader is not None
    build_cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_cache)
    return build_cache


def test_skip_existing_rebuilds_only_a_stale_frame_cache(collection, tmp_path):
    build_cache = load_build_cache()
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    meta_path = frame_cache_dir(copy / "train") / "meta.json"

    def build_id():
        return json.loads(meta_path.read_text())["build_id"]

    before = build_id()
    build_cache.main(["frames", "--skip-existing", str(copy / "train")])
    assert build_id() == before  # still valid: skipped
    sidecar = copy / "train" / "meta" / "jepa_agent.json"  # the split relabelled in place
    relabelled = json.loads(sidecar.read_text())
    relabelled["split"] = "train-relabelled"
    sidecar.write_text(json.dumps(relabelled))
    with pytest.raises(ValueError, match="other episodes"):
        LeRobotV3Reader(copy / "train").attach_frame_cache()
    build_cache.main(["frames", "--skip-existing", str(copy / "train")])
    assert build_id() != before  # stale: rebuilt
    LeRobotV3Reader(copy / "train").attach_frame_cache()


def test_skip_existing_rebuilds_a_cache_whose_data_file_is_truncated(collection, tmp_path):
    build_cache = load_build_cache()
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    frames = frame_cache_dir(copy / "train") / "frames.npy"
    with open(frames, "r+b") as f:  # a copy that stopped partway
        f.truncate(frames.stat().st_size // 2)
    reader = LeRobotV3Reader(copy / "train")
    cache = FrameCache.open(
        copy / "train", reader.episode_lengths, reader.episode_fingerprint()
    )  # the lazy open passes ...
    with pytest.raises(ValueError, match="truncated"):
        cache.verify()  # ... the check skip-existing makes does not
    build_cache.main(["frames", "--skip-existing", str(copy / "train")])
    FrameCache.open(copy / "train", reader.episode_lengths, reader.episode_fingerprint()).verify()


def test_a_build_puts_back_the_cache_a_killed_swap_moved_out(collection, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    out = frame_cache_dir(copy / "train")
    build_id = json.loads((out / "meta.json").read_text())["build_id"]
    old = out.parent / f".{out.name}.old-killed"  # moved out, the new one never moved in
    old.mkdir()
    out.rename(old / out.name)
    (out.parent / f".{out.name}.tmp-killed").mkdir()  # the killed build's directory
    with pytest.raises(RuntimeError, match="interrupted"), building(out, overwrite=True):
        raise RuntimeError("interrupted")  # a build that fails puts nothing new in place
    assert json.loads((out / "meta.json").read_text())["build_id"] == build_id
    left = sorted(p.name for p in out.parent.iterdir() if p.name.startswith(f".{out.name}."))
    assert left == [f".{out.name}.lock"]  # no old or temporary directory left


def test_a_frame_cache_rebuilds_from_the_video_even_through_a_reader_reading_it(
    collection, tmp_path
):
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    frames = frame_cache_dir(copy / "train") / "frames.npy"
    stale = np.load(frames, mmap_mode="r+")
    stale[:] = 0  # a cache that no longer holds the video's pixels
    stale.flush()
    del stale
    reader = LeRobotV3Reader(copy / "train")
    reader.attach_frame_cache()  # frames() now reads the stale cache ...
    assert int(reader.frames(0, [0]).max()) == 0
    write_frame_cache(reader, overwrite=True)  # ... but a rebuild decodes the video
    fresh, video = LeRobotV3Reader(copy / "train"), LeRobotV3Reader(copy / "train")
    fresh.attach_frame_cache()
    for e, n in enumerate(video.episode_lengths):
        assert torch.equal(fresh.frames(e, list(range(n))), video.frames(e, list(range(n))))


def test_frame_caches_serve_every_camera_view_and_a_feature_cache_only_one(tmp_path):
    """A collection read with a sibling camera view (``views``) reads every view's frames
    from that view's own frame cache; a feature cache holds one camera, so it is refused
    when another camera is named."""
    g = torch.Generator().manual_seed(9)

    def write_view(out: Path, view: str) -> None:
        writer = CollectionWriter(Spec(), "toy", out, view=view)
        episodes = [
            Episode(
                states=torch.arange(n * 3, dtype=torch.float32).view(n, 3),
                actions=torch.cat([torch.rand(n - 1, 2, generator=g), torch.zeros(1, 2)]),
                rewards=torch.zeros(n),
                frames=torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g),
                proprio=torch.zeros(n, 2),
            )
            for n in (6, 7)
        ]
        writer.add_split("train", iter(episodes), {"path": view})
        writer.write("toy")

    write_view(tmp_path / "task" / "play", "side")
    write_view(tmp_path / "task" / "play-wrist", "wrist")
    side, wrist = tmp_path / "task" / "play" / "train", tmp_path / "task" / "play-wrist" / "train"
    for split in (side, wrist):
        write_frame_cache(LeRobotV3Reader(split))
    views = ["side", "wrist"]
    decoded = CollectionDataset(Spec(), "toy", side, views=views)
    cached = CollectionDataset(Spec(), "toy", side, views=views, frame_cache=True)
    assert all(r.frame_cache is not None for readers in cached.view_readers for r in readers)
    for e in range(len(decoded)):
        n = decoded.get_seq_length(e)
        frames = cached.load_visual_frames(e, range(n))
        assert frames.shape[1] == 6  # both cameras' RGB on the channel axis
        assert torch.equal(frames, decoded.load_visual_frames(e, range(n)))
    with pytest.raises(ValueError, match="one camera"):
        CollectionDataset(Spec(), "toy", side, views=views, frozen_features="toy")
    # ... nor is one built from another camera into the side split's cache folder
    wrist_only = CollectionDataset(Spec(), "toy", side, views=["wrist"])
    out = feature_cache_dir(side, "toy")
    with pytest.raises(ValueError, match="one camera"):
        write_feature_cache(wrist_only, wrist_only.readers[0], dino(), out, meta={}, device="cpu")
    assert not out.exists()
    # views that leave out the collection's own camera read the sibling's frame cache
    # alone: the side split's is not needed
    shutil.rmtree(frame_cache_dir(side))
    wrist_cached = CollectionDataset(Spec(), "toy", side, views=["wrist"], frame_cache=True)
    assert wrist_cached.readers[0].frame_cache is None
    assert wrist_cached.view_readers[0][0].frame_cache is not None
    for e in range(len(wrist_only)):
        n = wrist_only.get_seq_length(e)
        assert torch.equal(
            wrist_cached.load_visual_frames(e, range(n)), wrist_only.load_visual_frames(e, range(n))
        )


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../videos", "a/b", "toy*", "t?y", "[t]oy", ".toy", ".x.tmp-1"]
)
def test_a_feature_cache_name_is_one_folder_name(name):
    with pytest.raises(ValueError, match="one folder name"):
        feature_cache_dir("split", name)


def test_a_negative_episode_reads_no_cached_rows():
    offsets = np.array([0, 3, 5])
    np.testing.assert_array_equal(episode_rows(offsets, 1, [0, 1]), [3, 4])
    for episode in (-1, 2):
        with pytest.raises(IndexError, match="outside a cache of 2 episodes"):
            episode_rows(offsets, episode, [0])


def test_a_batch_draws_a_random_transform_per_item():
    def jitter(x):  # one random offset per call
        return x + torch.rand(())

    frames = torch.zeros(2, 3, 3, 4, 4, dtype=torch.uint8)  # (B, T, C, H, W)
    out = finish_frames(frames, jitter)
    assert out.shape == (2, 3, 3, 4, 4)
    for item in out:  # one draw for an item's frames ...
        assert torch.equal(item, item[:1].expand_as(item))
    assert not torch.equal(out[0], out[1])  # ... and another for the next item
    one = finish_frames(frames[0], jitter)  # an item alone: one call
    assert torch.equal(one, one[:1].expand_as(one))


def test_a_random_frame_transform_is_refused_for_a_feature_cache(collection, tmp_path):
    _, trajs = collection.load()
    dset = trajs["train"]
    dset.transform = lambda x: x + torch.rand(())  # random: a cache would freeze one draw
    with pytest.raises(ValueError, match="transform is random"):
        write_feature_cache(dset, dset.readers[0], dino(), tmp_path / "toy", meta={}, device="cpu")


def test_cached_tokens_take_the_encoders_dtype():
    """Under a planner's bf16-full the encoder is bf16, and float16 cached tokens must reach
    its projector in bf16, as the backbone's own tokens do."""
    encoder = projected().to(torch.bfloat16)
    tokens = torch.randn(1, 2, *encoder.frozen_shape, dtype=torch.float16)
    assert encoder.encode_frozen(tokens).dtype == torch.bfloat16


# -- build guarantees -------------------------------------------------------------------


@pytest.mark.parametrize("umask", [0o002, 0o022])
def test_a_cache_and_its_files_take_their_mode_from_the_umask(collection, tmp_path, umask):
    """A cache one user builds is readable by the others its umask lets in (not a private
    0700 temporary directory renamed into place), as is its lock."""
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    frames_lock = frame_cache_dir(copy / "train")
    frames_lock.with_name(f".{frames_lock.name}.lock").unlink()  # made under another umask
    before = os.umask(umask)
    try:
        frames = write_frame_cache(LeRobotV3Reader(copy / "train"), overwrite=True)
        _, trajs = collection.loader(
            default_transform(IMG), n_rollout=None, data_path=str(copy), num_pred=1
        )
        dset = trajs["train"]
        features = write_feature_cache(
            dset,
            dset.readers[0],
            dino(),
            feature_cache_dir(copy / "train", "fresh"),
            meta={},
            device="cpu",
            num_workers=0,
            shard_bytes=1,
        )
    finally:
        os.umask(before)
    assert frames is not None and features is not None
    for cache in (frames, features):
        assert stat.S_IMODE(cache.stat().st_mode) == 0o777 & ~umask
        for f in cache.iterdir():
            assert stat.S_IMODE(f.stat().st_mode) == 0o666 & ~umask, f.name
        lock = cache.with_name(f".{cache.name}.lock")
        assert stat.S_IMODE(lock.stat().st_mode) == 0o666 & ~umask


def test_a_lock_that_fails_for_another_reason_is_not_taken_for_a_running_build(
    tmp_path, monkeypatch
):
    def flock(fd, operation):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", flock)
    with pytest.raises(OSError) as err, building(tmp_path / "cache", overwrite=False):
        pass
    assert err.value.errno == errno.ENOLCK and not isinstance(err.value, FileExistsError)


def test_two_skip_existing_builds_at_once_build_the_cache_once(collection, tmp_path, monkeypatch):
    """The second build waits for the first one's lock, then finds the cache valid under it
    and skips, rather than failing on the lock or building again."""
    build_cache = load_build_cache()
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    shutil.rmtree(frame_cache_dir(copy / "train"))
    decoded: list[int] = []
    decode = LeRobotV3Reader.decode

    def slow_decode(self, episode, indices):
        decoded.append(episode)
        time.sleep(0.05)  # long enough for the other build to reach the lock
        return decode(self, episode, indices)

    monkeypatch.setattr(LeRobotV3Reader, "decode", slow_decode)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            build_cache.main(["frames", "--skip-existing", str(copy / "train")])
        except BaseException as err:
            errors.append(err)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    reader = LeRobotV3Reader(copy / "train")
    assert sorted(decoded) == list(range(reader.num_episodes))  # each episode decoded once
    FrameCache.open(reader.root, reader.episode_lengths, reader.episode_fingerprint()).verify()


def test_skip_existing_keeps_the_cache_a_killed_swap_moved_out(collection, tmp_path, caplog):
    """A swap killed between moving the old cache out and the new one in leaves no cache in
    place: skip-existing puts the old one back under the lock, says so, and keeps it."""
    build_cache = load_build_cache()
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    out = frame_cache_dir(copy / "train")
    build_id = json.loads((out / "meta.json").read_text())["build_id"]
    old = out.parent / f".{out.name}.old-killed"
    old.mkdir()
    out.rename(old / out.name)
    with caplog.at_level(logging.WARNING):
        build_cache.main(["frames", "--skip-existing", str(copy / "train")])
    assert json.loads((out / "meta.json").read_text())["build_id"] == build_id  # not rebuilt
    assert "put back" in caplog.text and not old.exists()


# -- row files ----------------------------------------------------------------------------


def test_row_files_read_runs_of_rows_in_one_read_each(tmp_path, monkeypatch):
    path = tmp_path / "rows.npy"
    data = np.arange(10 * 3 * 2, dtype=np.float16).reshape(10, 3, 2)
    with NpyWriter(path, 10, (3, 2), np.float16) as out:
        for start in range(0, 10, 4):  # chunks of 4, 4, 2
            out.write(data[start : start + 4])
    assert np.array_equal(np.load(path), data)
    reads = []
    preadv = os.preadv

    def counting(fd, buffers, offset):
        reads.append(offset)
        return preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", counting)
    rows = NpyRows(path, (3, 2), np.float16, rows=10)
    picked = [3, 4, 5, 0, 1, 9, 2]
    assert np.array_equal(rows.read(np.asarray(picked)), data[picked])
    assert len(reads) == 4  # 3-5, 0-1, 9, 2
    assert rows.read(np.asarray([], dtype=np.int64)).shape == (0, 3, 2)
    with open(path, "r+b") as f:  # a file cut short after its header
        f.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="short read"):
        NpyRows(path, (3, 2), np.float16).read(np.asarray([9]))


def test_a_row_file_writer_refuses_rows_its_header_does_not_name(tmp_path):
    with NpyWriter(tmp_path / "a.npy", 2, (3,), np.uint8) as out:
        with pytest.raises(ValueError, match="expected uint8"):
            out.write(np.zeros((1, 4), np.uint8))
        out.write(np.zeros((2, 3), np.uint8))
        with pytest.raises(ValueError, match="more than the 2 rows"):
            out.write(np.zeros((1, 3), np.uint8))
    with (
        pytest.raises(ValueError, match="1 rows written of 2"),
        NpyWriter(tmp_path / "b.npy", 2, (3,), np.uint8) as short,
    ):
        short.write(np.zeros((1, 3), np.uint8))


def test_a_process_keeps_a_bounded_number_of_row_files_open(collection, monkeypatch):
    """With a shard per row, a read of every frame touches every shard; at most
    MAX_OPEN_FILES stay open, the least recently read closed first, and the reads stay
    right. A pickled cache carries no descriptor into a worker."""
    monkeypatch.setattr(cache_io, "MAX_OPEN_FILES", 3)
    reader = LeRobotV3Reader(collection.root / "train")
    fingerprint = reader.episode_fingerprint()
    many = FeatureCache.open(reader.root, "toy", reader.valid_counts, fingerprint)
    one = FeatureCache.open(reader.root, "toy_shard", reader.valid_counts, fingerprint)
    assert len(many._shards) > 3
    for e, n in enumerate(reader.valid_counts):
        assert torch.equal(many.rows(e, list(range(n))), one.rows(e, list(range(n))))
        assert sum(s._fd is not None for s in many._shards) <= 3
    last = many._shards[-1]
    assert last._fd is not None  # the most recently read stays open
    clone = pickle.loads(pickle.dumps(many))
    assert all(s._fd is None for s in clone._shards)


# -- build_cache.py ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def point_maze(tmp_path_factory) -> Collection:
    """A point-maze collection with no caches, for runs of the dataset config."""
    src = tmp_path_factory.mktemp("pm_src")
    point_maze_source(src, torch.Generator().manual_seed(3))
    out = tmp_path_factory.mktemp("pm") / "point_maze"
    frames_kind(src, out)
    return Collection(out, load_point_maze_slice_train_val)


def test_build_cache_composes_a_run_config_and_builds_features(point_maze, tmp_path, monkeypatch):
    """``build_cache.py features`` end to end: the training config composed from the
    overrides, one side built (``--split valid``), the data path left out of the record,
    ``--skip-existing`` keeping a valid cache and rebuilding one of another precision, and a
    build over frames read from a frame cache (``+dataset.frame_cache=true``) giving the same
    features as one over the video."""
    build_cache = load_build_cache()
    monkeypatch.chdir(tmp_path)  # outputs of any kind land here, not in the checkout
    root = tmp_path / "point_maze"
    shutil.copytree(point_maze.root, root)
    overrides = [
        "dataset=point_maze",
        f"dataset.data_path={root}",
        "model/encoder=dino",
        f"model.image_size={IMG}",
    ]
    command = ["features", "--name", "e2e", "--split", "valid", "--num-workers", "0"]
    build_cache.main([*command, *overrides])
    assert not feature_cache_dir(root / "train", "e2e").exists()  # only the valid side
    val = LeRobotV3Reader(root / "val")
    meta_path = feature_cache_dir(root / "val", "e2e") / "meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["overrides"] == [
        "dataset=point_maze",
        "model/encoder=dino",
        f"model.image_size={IMG}",
    ]
    assert meta["transform"] == TRANSFORM and meta["mixed_precision"] == "no"  # CPU: float32
    cache = FeatureCache.open(val.root, "e2e", val.valid_counts, val.episode_fingerprint())
    _, trajs = point_maze.load(data_path=str(root))
    for e, n in enumerate(val.valid_counts):  # the backbone's tokens of the served frames
        with torch.no_grad():
            want = dino().frozen_features(trajs["valid"].load_visual_frames(e, range(n))[None])
        torch.testing.assert_close(
            cache.rows(e, list(range(n))).float(), want[0], atol=2e-3, rtol=2e-3
        )

    build_cache.main([*command, "--skip-existing", *overrides])
    assert json.loads(meta_path.read_text())["build_id"] == meta["build_id"]  # valid: kept
    meta_path.write_text(json.dumps({**meta, "mixed_precision": "bf16"}))
    build_cache.main([*command, "--skip-existing", *overrides])
    rebuilt = json.loads(meta_path.read_text())
    assert rebuilt["build_id"] != meta["build_id"] and rebuilt["mixed_precision"] == "no"

    write_frame_cache(val)
    build_cache.main([*command, "--overwrite", *overrides, "+dataset.frame_cache=true"])
    from_frames = FeatureCache.open(val.root, "e2e", val.valid_counts, val.episode_fingerprint())
    for e, n in enumerate(val.valid_counts):
        assert torch.equal(from_frames.rows(e, list(range(n))), cache.rows(e, list(range(n))))


def test_build_cache_composes_a_project_config(point_maze, tmp_path, monkeypatch):
    """``--config-dir``/``--config-name`` compose a project's config, which searches the
    package's configs, as its train.py does."""
    build_cache = load_build_cache()
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "point_maze"
    shutil.copytree(point_maze.root, root)
    project = Path(__file__).parents[2] / "projects" / "temporal-straightening" / "configs"
    build_cache.main(
        [
            "features",
            "--config-dir",
            str(project),
            "--config-name",
            "train",
            "--name",
            "project",
            "--split",
            "train",
            "--num-workers",
            "0",
            f"dataset.data_path={root}",
            "model/encoder=dino",
            f"model.image_size={IMG}",
        ]
    )
    train = LeRobotV3Reader(root / "train")
    FeatureCache.open(train.root, "project", train.valid_counts, train.episode_fingerprint())


def test_the_tdmpc2_trainer_refuses_a_feature_cache(point_maze, tmp_path):
    """Its encoder reads frames only: features are refused alone and beside frames."""
    from hydra import compose, initialize_config_module

    from jepa_agent.training.train_tdmpc2 import TDMPC2Trainer

    root = tmp_path / "point_maze"
    shutil.copytree(point_maze.root, root)
    _, trajs = point_maze.load(data_path=str(root))
    for dset in trajs.values():
        write_frame_cache(dset.readers[0])
        write_feature_cache(
            dset,
            dset.readers[0],
            dino(),
            feature_cache_dir(dset.readers[0].root, "toy"),
            meta={},
            device="cpu",
            num_workers=0,
        )
    for frame_cache in ([], ["+dataset.frame_cache=true"]):
        overrides = [
            "dataset=point_maze",
            f"dataset.data_path={root}",
            "+dataset.frozen_features=toy",
            *frame_cache,
        ]
        with initialize_config_module("jepa_agent.configs", version_base="1.3"):
            cfg = compose(config_name="train_tdmpc2", overrides=overrides)
        with pytest.raises(ValueError, match="reads frames and no frozen features"):
            TDMPC2Trainer(cfg)


# -- what a run records -------------------------------------------------------------------


def test_a_run_records_the_cache_builds_it_trained_on(point_maze, tmp_path, monkeypatch):
    """Each split's cache builds go into the dataset's records and from the trainer into its
    checkpoints, beside the data they were built from."""
    from hydra import compose, initialize_config_module

    from jepa_agent.models.checkpoint import load_checkpoint

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "point_maze"
    shutil.copytree(point_maze.root, root)
    _, plain = point_maze.load(data_path=str(root))
    assert plain["train"].cache_records == []
    builds = {}
    for split, dset in plain.items():
        reader = dset.readers[0]
        write_frame_cache(reader)
        write_feature_cache(
            dset,
            reader,
            dino(),
            feature_cache_dir(reader.root, "toy"),
            meta={},
            device="cpu",
            num_workers=0,
        )
        builds[split] = {
            "frame_cache": json.loads((frame_cache_dir(reader.root) / "meta.json").read_text())[
                "build_id"
            ],
            "feature_cache": {
                "name": "toy",
                "build_id": json.loads(
                    (feature_cache_dir(reader.root, "toy") / "meta.json").read_text()
                )["build_id"],
            },
        }
    _, both = point_maze.load(data_path=str(root), frame_cache=True, frozen_features="toy")
    for split, dset in both.items():
        assert dset.cache_records == [{"split": str(dset.readers[0].root), **builds[split]}]

    from jepa_agent.training import Trainer

    overrides = [
        "dataset=point_maze",
        f"dataset.data_path={root}",
        "+dataset.frame_cache=true",
        "model/encoder=resnet_spatial",
        "model.encoder.dim=8",
        f"model.image_size={IMG}",
        "model.predictor.num_hist=2",
        "model.predictor.num_pred=1",
        "model.action_emb_dim=4",
        "model.proprio_emb_dim=3",
        "model.predictor.depth=1",
        "model.predictor.heads=2",
        "model.predictor.mlp_dim=16",
        "model/head@model.heads.decoder=none",
        "model/objective=latent",
        "frameskip=1",
        "training.batch_size=2",
        "training.num_workers=0",
        "training.mixed_precision=no",
    ]
    with initialize_config_module("jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    trainer = Trainer(cfg)
    trainer.save_ckpt()
    recorded = load_checkpoint("checkpoints/model_latest.pt").meta["caches"]
    assert recorded == [
        {"split": str(root / "train"), "frame_cache": builds["train"]["frame_cache"]},
        {"split": str(root / "val"), "frame_cache": builds["valid"]["frame_cache"]},
    ]


def test_the_recorded_video_digests_join_the_fingerprint(collection, tmp_path):
    """A re-render in place rewrites the sha256 the collection records for its videos
    (the converter's manifest, the published checksums), so a cache whose split's record
    changed is refused even when the videos' sizes and ends did not. Checksums that agree
    with the manifest (a push writing them) leave the cache valid; a split outside a
    collection has no record to join."""
    from jepa_agent.hub import write_checksums

    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    reader = LeRobotV3Reader(copy / "train")
    outputs = json.loads((copy / "manifest.json").read_text())["outputs"]
    videos = [f"train/{f}" for f in reader.video_files()]
    assert reader._recorded_video_digests() == {v: [outputs[v]] for v in videos}

    write_checksums(copy)  # as a push writes them: the same digests
    LeRobotV3Reader(copy / "train").attach_frame_cache()
    lines = (copy / "checksums.sha256").read_text().splitlines()
    (copy / "checksums.sha256").write_text(
        "\n".join(
            ("f" * 64 + "  " + videos[0]) if line.endswith(videos[0]) else line for line in lines
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="other episodes"):
        LeRobotV3Reader(copy / "train").attach_frame_cache()
    write_checksums(copy)

    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["outputs"][videos[0]] = "0" * 64
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="other episodes"):
        LeRobotV3Reader(copy / "train").attach_frame_cache()

    alone = tmp_path / "alone"
    shutil.copytree(collection.root / "train", alone / "train")
    assert LeRobotV3Reader(alone / "train")._recorded_video_digests() == {}


def test_the_backbone_weights_hash_in_any_dtype():
    """The identity of a bf16 backbone hashes its raw bytes (numpy holds no bf16); a float32
    one's digest is the bytes numpy gives."""
    import hashlib

    enc = dino()
    digest = hashlib.sha256()
    for key, value in sorted(enc.base_model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    assert enc.cache_identity()["weights_sha256"] == digest.hexdigest()
    half = enc.to(torch.bfloat16).cache_identity()["weights_sha256"]
    assert half != digest.hexdigest()


def test_a_split_without_frames_is_refused_with_a_clear_error(tmp_path):
    from jepa_agent.data.visual_obs import VisualObs

    class Empty(VisualObs):
        """One episode with no valid frames."""

        transform = None

        def __init__(self) -> None:
            self.readers = [self.reader]

        reader = SimpleNamespace(
            root=tmp_path / "split",
            num_episodes=1,
            valid_counts=[0],
            episode_lengths=[0],
            decode=None,
            video_files=list,
            episode_fingerprint=str,
        )

        def __len__(self) -> int:
            return 1

    dset = Empty()
    with pytest.raises(ValueError, match="no frames to encode"):
        write_feature_cache(dset, dset.reader, dino(), tmp_path / "toy", meta={}, device="cpu")
    with pytest.raises(ValueError, match="no frames to cache"):
        write_frame_cache(dset.reader)


def test_a_coin_flip_transform_is_refused_for_a_feature_cache(collection, tmp_path):
    """A flip half the time can agree with itself twice; the probe's 16 seeds catch it."""
    _, trajs = collection.load()
    dset = trajs["train"]
    dset.transform = lambda x: x.flip(-1) if torch.rand(()) < 0.5 else x
    blank = dset.load_raw_frames  # blank frames: a flip leaves them unchanged
    dset.load_raw_frames = lambda e, idx: torch.zeros_like(blank(e, idx))
    with pytest.raises(ValueError, match="transform is random"):
        write_feature_cache(dset, dset.readers[0], dino(), tmp_path / "toy", meta={}, device="cpu")


def test_a_split_n_rollout_leaves_out_needs_no_cache(tmp_path):
    g = torch.Generator().manual_seed(4)
    writer = CollectionWriter(Spec(), "toy", tmp_path / "play")
    for split in ("a", "b"):
        episodes = [
            Episode(
                states=torch.arange(n * 3, dtype=torch.float32).view(n, 3) + 1,
                actions=torch.cat([torch.rand(n - 1, 2, generator=g), torch.zeros(1, 2)]),
                rewards=torch.zeros(n),
                frames=torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g),
                proprio=torch.zeros(n, 2),
            )
            for n in (6, 7)
        ]
        writer.add_split(split, iter(episodes), {"path": split})
    writer.write("toy")
    first, second = tmp_path / "play" / "a", tmp_path / "play" / "b"
    write_frame_cache(LeRobotV3Reader(first))  # b is never cached
    cached = CollectionDataset(Spec(), "toy", [first, second], n_rollout=2, frame_cache=True)
    assert [r.root for r in cached.loaded_readers] == [first]
    with pytest.raises(FileNotFoundError, match="no frame cache"):
        CollectionDataset(Spec(), "toy", [first, second], frame_cache=True)


def test_skip_existing_rebuilds_a_cache_whose_record_lacks_a_field(collection, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_cache", Path(__file__).parents[2] / "scripts" / "build_cache.py"
    )
    assert spec is not None and spec.loader is not None
    build_cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_cache)
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    meta_path = frame_cache_dir(copy / "train") / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["shape"]
    meta_path.write_text(json.dumps(meta))
    reader = LeRobotV3Reader(copy / "train")
    with pytest.raises(ValueError, match=r"lacks \['shape'\]"):
        FrameCache.open(copy / "train", reader.episode_lengths, reader.episode_fingerprint())
    build_cache.main(["frames", "--skip-existing", str(copy / "train")])
    FrameCache.open(copy / "train", reader.episode_lengths, reader.episode_fingerprint()).verify()


def test_a_batch_dependent_transform_is_refused_for_a_feature_cache(collection, tmp_path):
    _, trajs = collection.load()
    dset = trajs["train"]
    dset.transform = lambda x: x - x.mean(0, keepdim=True)  # statistics over the frames given
    with pytest.raises(ValueError, match="depends on the other frames"):
        write_feature_cache(dset, dset.readers[0], dino(), tmp_path / "toy", meta={}, device="cpu")


def test_a_feature_cache_whose_record_lacks_its_transform_is_refused(collection, tmp_path):
    """A record without ``transform`` would otherwise equal a run with no transform."""
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    meta_path = feature_cache_dir(copy / "train", "toy") / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["transform"]
    meta_path.write_text(json.dumps(meta))
    reader = LeRobotV3Reader(copy / "train")
    with pytest.raises(ValueError, match=r"lacks \['transform'\]"):
        FeatureCache.open(copy / "train", "toy", reader.valid_counts, reader.episode_fingerprint())


def test_a_cache_build_and_a_collection_writer_never_run_at_once(collection, tmp_path):
    """A build holds its collection's lock, shared with other builds: a writer replacing
    the collection is refused while one runs, and a build while a writer holds it."""
    copy = tmp_path / "copy"
    shutil.copytree(collection.root, copy)
    reader = LeRobotV3Reader(copy / "train")
    frames, features = frame_cache_dir(copy / "train"), feature_cache_dir(copy / "train", "toy")
    with building(frames, overwrite=True, collection=copy) as tmp:
        assert tmp is not None
        shutil.copytree(frames, tmp, dirs_exist_ok=True)
        with pytest.raises(FileExistsError, match="another writer"):
            CollectionWriter(Spec(), "toy", copy, overwrite=True)
        # a build of another cache of the collection shares the lock
        with building(features, overwrite=True, collection=copy) as other:
            assert other is not None
            shutil.copytree(features, other, dirs_exist_ok=True)
    writer = lock_beside(copy)  # as a CollectionWriter holds it
    try:
        with pytest.raises(FileExistsError, match="another writer"):
            write_frame_cache(reader, overwrite=True)
    finally:
        os.close(writer)
    write_frame_cache(reader, overwrite=True)  # released: the build proceeds
    CollectionWriter(Spec(), "toy", copy, overwrite=True).discard()  # and so does a writer


def test_a_replaced_folder_is_moved_aside_under_the_umask(tmp_path, monkeypatch):
    """The folder holding the old copy during a swap is as writable as its neighbours, so
    another user of a shared folder can recover a swap killed partway."""
    out, new = tmp_path / "cache", tmp_path / "new"
    out.mkdir()
    new.mkdir()
    real, modes = Path.rename, []

    def rename(self, target):
        if self == out:
            modes.append(Path(target).parent.stat().st_mode & 0o777)
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    previous = os.umask(0o002)
    try:
        replace_dir(new, out)
    finally:
        os.umask(previous)
    assert modes == [0o775]
    assert [p.name for p in tmp_path.iterdir()] == ["cache"]
