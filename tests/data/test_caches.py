"""Frame caches and feature caches over tiny point-maze, two-room and two-split collections:
a frame cache holds exactly the decoded frames, a feature cache the frozen backbone's tokens of
the frames a dataset serves, alone or beside them; the encoder maps the features to what it
computes from frames; and both caches are refused when they no longer match the split or the
run."""

import json
import pickle
import shutil
import subprocess
import sys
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

from jepa_agent.data.collection import (  # noqa: E402
    CollectionDataset,
    CollectionWriter,
    Episode,
    load_collection_slice_train_val,
)
from jepa_agent.data.envs.point_maze import load_point_maze_slice_train_val  # noqa: E402
from jepa_agent.data.envs.tworoom import load_tworoom_slice_train_val  # noqa: E402
from jepa_agent.data.feature_cache import (  # noqa: E402
    FeatureCache,
    cache_identity,
    check_feature_caches,
    check_feature_meta,
    feature_cache_dir,
    finish_frames,
    require_frames,
    write_feature_cache,
)
from jepa_agent.data.frame_cache import (  # noqa: E402
    FrameCache,
    _swap_in,
    building,
    frame_cache_dir,
    write_frame_cache,
)
from jepa_agent.data.lerobot import LeRobotV3Reader, convert_frames  # noqa: E402
from jepa_agent.data.transforms import default_transform  # noqa: E402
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
        return self.loader(
            default_transform(IMG),
            data_path=str(self.root),
            num_hist=2,
            num_pred=1,
            frameskip=2,
            **kwargs,
        )


def point_maze_source(src: Path, g: Any) -> None:
    """Point-maze layout: per-episode lengths, HWC frames."""
    torch.save(torch.randn(N, T, 4, generator=g).double(), src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.tensor(SEQ), src / "seq_lengths.pth")
    for e, n in enumerate(SEQ):
        frames = torch.randint(0, 256, (n, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


def tworoom_source(src: Path, g: Any) -> None:
    """Two-room layout: no lengths, CHW frames, one frame more than states and actions."""
    torch.save(torch.rand(N, T, 2, generator=g) + 30, src / "states.pth")
    torch.save(torch.rand(N, T, 2, generator=g) - 0.5, src / "actions.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 20, src / "door_locations.pth")
    torch.save(torch.rand(N, T, 1, generator=g) + 40, src / "wall_locations.pth")
    for e in range(N):
        frames = torch.randint(0, 256, (T + 1, 3, H, H), dtype=torch.uint8, generator=g)
        torch.save(frames, src / "obses" / f"episode_{e:03d}.pth")


SOURCES = {
    "point_maze": (point_maze_source, load_point_maze_slice_train_val),
    "tworoom": (tworoom_source, load_tworoom_slice_train_val),
}


@pytest.fixture(scope="module", params=sorted(SOURCES))
def collection(request, tmp_path_factory) -> Collection:
    """A collection in LeRobot v3.0 (train and val), with a frame cache and a feature cache
    (``toy``, one shard per episode) beside each split, built from its loader's datasets."""
    write_source, loader = SOURCES[request.param]
    src = tmp_path_factory.mktemp("src")
    (src / "obses").mkdir()
    write_source(src, torch.Generator().manual_seed(3))
    out = tmp_path_factory.mktemp("v3") / "v3"
    convert_frames(src, out, fps=10, task="reach", robot_type="sim", split_ratio=0.5)
    c = Collection(out, loader)
    torch.manual_seed(0)
    hub = FrameBackbone()
    torch.hub.load, saved = (lambda *a, **k: hub), torch.hub.load  # module scope: no monkeypatch
    try:
        _, trajs = c.load()
        for dset in trajs.values():
            reader = dset.readers[0]
            write_frame_cache(reader)
            # "toy": every episode its own shard; "toy_shard": all episodes in one shard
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
        assert len(cache.meta["shards"]) == len(dset) > 1  # one shard per episode, read across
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
    assert meta["shape"] == [sum(LeRobotV3Reader(collection.root / "train").valid_counts), 4, WIDTH]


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
    assert len(meta["shards"]) == (1 if name == "toy_shard" else len(trajs["valid"]))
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
    with pytest.raises(ValueError, match="nothing to reconstruct"):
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
        with pytest.raises(FileExistsError, match="another build"):
            write_feature_cache(dset, dset.readers[0], dino(), out, meta={}, overwrite=True)
    finally:
        holder.kill()
        holder.wait()
    # the holder is gone (killed, as a preempted job would be): the next build proceeds
    with building(out, overwrite=True) as tmp:
        shutil.copytree(out, tmp, dirs_exist_ok=True)


HOLD_LOCK = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR)
fcntl.lockf(fd, fcntl.LOCK_EX)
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
        _swap_in(new, out)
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
    require_frames(frames.values(), "decoder probe")  # frames pass ...
    require_frames(both.values(), "decoder probe")  # ... and so do features with frames
    with pytest.raises(ValueError, match="decoder probe needs frames"):
        require_frames(features.values(), "decoder probe")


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
    meta = json.loads((out / "meta.json").read_text())
    assert meta["mixed_precision"] == "no" and meta["autocast"] is None  # float32 on CPU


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


def test_a_build_in_chunks_matches_a_build_in_whole_episodes(collection):
    _, trajs = collection.load()
    dset = trajs["train"]
    reader = dset.readers[0]
    write_feature_cache(  # every episode in chunks of two frames, the last one shorter
        dset,
        reader,
        dino(),
        feature_cache_dir(reader.root, "toy_chunk2"),
        meta={},
        device="cpu",
        num_workers=0,
        batch_frames=2,
        shard_bytes=1,
        overwrite=True,
    )
    fingerprint = reader.episode_fingerprint()
    whole = FeatureCache.open(reader.root, "toy", reader.valid_counts, fingerprint)
    chunked = FeatureCache.open(reader.root, "toy_chunk2", reader.valid_counts, fingerprint)
    for e, n in enumerate(reader.valid_counts):
        assert torch.equal(chunked.rows(e, list(range(n))), whole.rows(e, list(range(n))))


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


def test_skip_existing_rebuilds_only_a_stale_frame_cache(collection, tmp_path):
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
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_cache", Path(__file__).parents[2] / "scripts" / "build_cache.py"
    )
    assert spec is not None and spec.loader is not None
    build_cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_cache)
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
    with pytest.raises(ValueError, match="build it without views"):
        write_feature_cache(wrist_only, wrist_only.readers[0], dino(), out, meta={}, device="cpu")
    assert not out.exists()


@pytest.mark.parametrize("name", ["", ".", "..", "../videos", "a/b"])
def test_a_feature_cache_name_is_one_folder_name(name):
    with pytest.raises(ValueError, match="one folder name"):
        feature_cache_dir("split", name)


def test_cached_tokens_take_the_encoders_dtype():
    """Under a planner's bf16-full the encoder is bf16, and float16 cached tokens must reach
    its projector in bf16, as the backbone's own tokens do."""
    encoder = projected().to(torch.bfloat16)
    tokens = torch.randn(1, 2, *encoder.frozen_shape, dtype=torch.float16)
    assert encoder.encode_frozen(tokens).dtype == torch.bfloat16
