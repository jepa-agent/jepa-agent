"""Frozen features: the output of an encoder's frozen part, cached per split.

An encoder whose backbone never trains (DINO-WM's frozen DINOv2, also under a trainable
projector) spends most of a run's data loading decoding video and much of its forward pass
re-encoding the same frames. A feature cache runs the frozen part once over every frame;
training then reads its output, the *frozen features*, under the ``frozen_features``
observation key, skips the backbone, and still trains whatever follows it
(:meth:`~jepa_agent.models.encoders.DinoV2Encoder.encode_frozen`). The checkpoint holds the
whole encoder, so planning encodes pixels as before.

A cache sits beside the split it encodes, at ``<split>/.frozen_features/<name>/``, hidden so
that ``ja data verify`` and ``ja data push`` leave it out of the collection; a cache goes to
the Hub in a dataset repo of its own:

- ``tokens-NNNNN.npy``: every valid frame's frozen features, the split's episodes in order,
  in shards of whole episodes (a few GB each, so a cache uploads to the Hub file by file),
  ``(frames, tokens, dim)`` float16, read with positional reads
  (:class:`~jepa_agent.data.frame_cache.NpyRows`);
- ``meta.json``: what produced it: the backbone's identity, the frame transform, the
  autocast precision, the episode lengths and fingerprint, and the shards.

Build one with ``scripts/build_cache.py features``; a dataset reads it with
``frozen_features=<name>``
(:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.attach_feature_cache`), and also serves the
frames when a frame cache is attached too (``frame_cache=true``).
:meth:`FeatureCache.open` refuses a cache built from other episodes than the split holds, and
:func:`check_feature_meta` one whose backbone or transform differ from the training run's.
"""

import json
import logging
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from jepa_agent.data.frame_cache import BuildGuard, NpyRows, building, episode_rows
from jepa_agent.models.base import FROZEN_FEATURES

log = logging.getLogger(__name__)

FORMAT = "jepa-agent/feature-cache/v1"
META = "meta.json"
_TOKEN_DTYPE = np.dtype(np.float16)
_FP16_MAX = float(np.finfo(np.float16).max)


def feature_cache_dir(split: str | Path, name: str) -> Path:
    """Where the cache ``name`` of one split lives. ``name`` is one folder name: a rebuild
    removes the folder it names, so ``..`` or a path would reach outside the caches."""
    if name in ("", ".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"a feature cache name is one folder name, got {name!r}")
    return Path(split) / ".frozen_features" / name


@dataclass
class FeatureCache:
    """One split's cache."""

    root: Path
    meta: dict[str, Any]
    offsets: np.ndarray  # first row of every episode, then the total
    shard_first: np.ndarray  # first episode of every shard
    _shards: list[NpyRows] = field(repr=False)

    @classmethod
    def open(
        cls, split: str | Path, name: str, valid_counts: list[int], fingerprint: str
    ) -> "FeatureCache":
        root = feature_cache_dir(split, name)
        meta_path = root / META
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"no feature cache {name!r} at {root}; "
                "build it with scripts/build_cache.py features"
            )
        meta = json.loads(meta_path.read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{root}: format {meta.get('format')!r}, expected {FORMAT!r}")
        if (
            list(meta["episode_lengths"]) != [int(n) for n in valid_counts]
            or meta.get("episodes_sha256") != fingerprint
        ):
            raise ValueError(f"{root} was built from other episodes than {split} holds")
        offsets = np.concatenate([[0], np.cumsum(meta["episode_lengths"])]).astype(np.int64)
        shard_first = np.asarray([s["episodes"][0] for s in meta["shards"]], dtype=np.int64)
        token_shape = tuple(meta["shape"][1:])
        guard = BuildGuard(meta_path, meta.get("build_id"))
        shards = [
            NpyRows(root / s["file"], token_shape, _TOKEN_DTYPE, guard, int(s["rows"]))
            for s in meta["shards"]
        ]
        return cls(root=root, meta=meta, offsets=offsets, shard_first=shard_first, _shards=shards)

    def verify(self) -> None:
        """Check that every token shard holds all its rows (:meth:`NpyRows.verify`)."""
        for shard in self._shards:
            shard.verify()

    def rows(self, episode: int, frames: list[int]) -> torch.Tensor:
        """The frozen features of ``frames`` of ``episode``: float16 ``(frames, tokens, dim)``."""
        rows = episode_rows(self.offsets, episode, frames)  # in the whole split
        k = int(np.searchsorted(self.shard_first, episode, side="right")) - 1
        first_row = self.offsets[self.shard_first[k]]  # the shard's first row in the split
        return torch.from_numpy(self._shards[k].read(rows - first_row))


def finish_frames(frames: torch.Tensor, transform: Callable | None) -> torch.Tensor:
    """uint8 frames ``(..., C, H, W)`` scaled to ``[0, 1]`` and transformed, on their device."""
    visual = frames / 255.0
    if transform is None:
        return visual
    lead = visual.shape[:-3]
    visual = transform(visual.reshape(-1, *visual.shape[-3:]))  # transforms take (N, C, H, W)
    return visual.reshape(*lead, *visual.shape[-3:])


class CachedVisualObs:
    """Visual observations of a dataset whose episodes live in LeRobot splits
    (``readers``). Frames come under ``visual`` and the frozen features of a feature cache
    under ``frozen_features``: frames only without a feature cache, features only with one,
    and both with a feature cache and a frame cache, read from the two caches. A dataset
    supplies ``readers``, ``transform`` and ``load_raw_frames``; one over several splits also
    overrides :meth:`_reader_episode`.

    With ``frames_uint8`` set, ``visual`` holds the raw frames, uint8 ``(T, C, H, W)``, and
    whoever reads them finishes them with :func:`finish_frames`: a training loop sets it in
    its loader workers and finishes each batch on the GPU, a quarter of the bytes to pass
    between processes and copy to the device."""

    readers: list[Any]
    transform: Callable | None
    frames_uint8: bool = False

    def attach_caches(self, *, frame_cache: bool, frozen_features: str | None) -> None:
        """Read every split's frames from its frame cache, and/or its feature cache
        ``frozen_features``."""
        for reader in self.readers:
            if frame_cache:
                reader.attach_frame_cache()
            if frozen_features is not None:
                reader.attach_feature_cache(frozen_features)

    def _reader_episode(self, idx: int) -> tuple[Any, int]:
        """The split and the episode in it that item ``idx`` is: for a dataset over one
        split, its episode ``idx``."""
        return self.readers[0], idx

    def load_raw_frames(self, episode_idx: int, frame_indices: Any) -> torch.Tensor:
        """The frames of one episode at ``frame_indices``, uint8 ``(T, H, W, C)``."""
        raise NotImplementedError

    def load_visual_frames(self, episode_idx: int, frame_indices: Any) -> torch.Tensor:
        """The frames at ``frame_indices`` as the model reads them, ``(T, C, H, W)``:
        scaled and transformed, or raw uint8 with ``frames_uint8``."""
        frames = self.load_raw_frames(episode_idx, frame_indices).permute(0, 3, 1, 2)
        return frames if self.frames_uint8 else finish_frames(frames, self.transform)

    def load_visual_obs(self, episode_idx: int, frame_indices: Any) -> dict[str, torch.Tensor]:
        """``{"visual": frames}``, ``{"frozen_features": features}``, or both (see the class)."""
        reader, episode = self._reader_episode(episode_idx)
        obs = {}
        if reader.feature_cache is not None:
            obs[FROZEN_FEATURES] = reader.feature_cache.rows(episode, list(frame_indices))
        if reader.feature_cache is None or reader.frame_cache is not None:
            obs["visual"] = self.load_visual_frames(episode_idx, frame_indices)
        return obs

    @property
    def feature_metas(self) -> list[dict[str, Any]]:
        """The records of the attached feature caches, one per split; empty without them."""
        return [r.feature_cache.meta for r in self.readers if r.feature_cache is not None]

    @property
    def serves_frames(self) -> bool:
        """Whether every item carries its frames (``visual``): not when a split serves
        frozen features without a frame cache."""
        return all(r.feature_cache is None or r.frame_cache is not None for r in self.readers)


class _Chunks(torch.utils.data.Dataset):
    """Every episode of one split ``reader`` of ``dataset``, in the split's order, as
    chunks of at most ``chunk`` frames served as the dataset serves its frames
    (``load_visual_frames``: decoded, scaled, transformed), so a DataLoader prepares them
    in parallel workers without passing whole episodes between processes."""

    def __init__(self, dataset: CachedVisualObs, reader: Any, chunk: int) -> None:
        self.dataset = dataset
        by_episode = {}
        for idx in range(len(dataset)):  # type: ignore[arg-type]
            owner, episode = dataset._reader_episode(idx)
            if owner is reader:
                by_episode[episode] = idx
        if sorted(by_episode) != list(range(reader.num_episodes)):
            raise ValueError(
                f"the dataset holds {len(by_episode)} of {reader.num_episodes} episodes of "
                f"{reader.root}; build a cache from the whole split (n_rollout=null)"
            )
        self.indices = [by_episode[e] for e in range(reader.num_episodes)]
        self.lengths = [int(n) for n in reader.valid_counts]
        #: (episode, first frame, stop) of every chunk, in order
        self.items = [
            (e, lo, min(lo + chunk, n))
            for e, n in enumerate(self.lengths)
            for lo in range(0, n, chunk)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> torch.Tensor:
        episode, lo, hi = self.items[k]
        return self.dataset.load_visual_frames(self.indices[episode], range(lo, hi))


def write_feature_cache(
    dataset: CachedVisualObs,
    reader: Any,
    encoder: Any,
    out: Path,
    *,
    meta: Mapping[str, Any],
    device: str | torch.device = "cuda",
    autocast_dtype: torch.dtype | None = torch.bfloat16,
    batch_frames: int = 256,
    num_workers: int = 8,
    shard_bytes: float = 4e9,
    overwrite: bool = False,
    progress: Callable[[str], None] = print,
) -> Path:
    """Encode every valid frame of the split ``reader`` (one of ``dataset.readers``), as
    ``dataset`` serves it, with the frozen part of ``encoder`` and write the cache to
    ``out``; ``meta`` adds fields to its ``meta.json``.

    ``encoder`` is the model's visual encoder (a
    :class:`~jepa_agent.models.encoders.DinoV2Encoder` or a subclass): its
    ``frozen_features`` map ``(1, t, C, H, W)`` frames to ``(1, t, tokens, dim)`` frozen
    features. Frames run under ``autocast_dtype`` on CUDA, the precision training encodes
    them at. The cache is built in a private temporary directory and renamed into place
    (:func:`~jepa_agent.data.frame_cache.building`), so an interrupted or concurrent build
    leaves no cache that looks finished.
    """
    identity = cache_identity(encoder)  # an encoder without a frozen part fails here
    others = getattr(dataset, "other_view_readers", [])
    if others:
        raise ValueError(
            f"a feature cache holds the camera of the split it sits in, but the dataset reads "
            f"{', '.join(str(r.root) for r in others)} too; build it without views"
        )
    chunks = _Chunks(dataset, reader, batch_frames)
    on_cuda = torch.device(device).type == "cuda"
    cast = autocast_dtype if on_cuda else None  # a CPU build runs in float32
    with building(out, overwrite=overwrite) as tmp:
        encoded = _encode(
            chunks,
            encoder.to(device).eval(),
            tmp,
            device=device,
            autocast_dtype=cast,
            num_workers=num_workers,
            shard_bytes=shard_bytes,
            progress=progress,
        )
        record = {
            **meta,
            "format": FORMAT,
            "encoder": identity,
            "dtype": "float16",
            "episode_lengths": chunks.lengths,
            "episodes_sha256": reader.episode_fingerprint(),
            "split": reader.sidecar.get("split", reader.root.name),
            "build_id": uuid.uuid4().hex,
            **encoded,
            # the precision the features were encoded at, as a run names it
            "mixed_precision": (
                "no" if cast is None else {torch.bfloat16: "bf16", torch.float16: "fp16"}[cast]
            ),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (tmp / META).write_text(json.dumps(record, indent=1))
    return out


def _encode(
    chunks: _Chunks,
    encoder: Any,
    tmp: Path,
    *,
    device: str | torch.device,
    autocast_dtype: torch.dtype | None,
    num_workers: int,
    shard_bytes: float,
    progress: Callable[[str], None],
) -> dict[str, Any]:
    """Encode ``chunks`` into float16 token shards of whole episodes in ``tmp``, under
    ``autocast_dtype`` when given; returns the shards and what the encoding measured."""
    lengths = chunks.lengths
    loader = torch.utils.data.DataLoader(
        chunks, batch_size=None, num_workers=num_workers, pin_memory=autocast_dtype is not None
    )
    cast = torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype else nullcontext()
    shards: list[dict[str, Any]] = []
    buffer: list[np.ndarray] = []  # finished episodes of the shard being filled
    first_episode, buffered, peak = 0, 0, 0.0

    def flush(stop: int) -> None:
        nonlocal buffer, buffered, first_episode
        name = f"tokens-{len(shards):05d}.npy"
        block = np.concatenate(buffer)
        np.save(tmp / name, block)
        shards.append({"file": name, "episodes": [first_episode, stop], "rows": len(block)})
        buffer, buffered, first_episode = [], 0, stop

    # the chunks of the episode being encoded, moved to the host as float16 one by one so
    # the device holds one chunk however long the episode
    parts: list[np.ndarray] = []
    with torch.inference_mode():
        for (episode, _lo, hi), frames in zip(chunks.items, loader, strict=True):
            with cast:
                x = frames.to(device, non_blocking=True)[None]
                z = encoder.frozen_features(x)[0].float()  # (t, tokens, dim)
            if not torch.isfinite(z).all():
                raise ValueError(f"episode {episode} encodes to non-finite features")
            peak = max(peak, float(z.abs().max()))
            if peak > _FP16_MAX:
                raise ValueError(f"features reach {peak}, beyond float16's range")
            parts.append(z.cpu().numpy().astype(np.float16))
            if hi < lengths[episode]:
                continue  # more chunks of this episode to come
            rows = np.concatenate(parts)
            parts = []
            buffer.append(rows)
            buffered += len(rows)
            if buffered * rows[0].size * 2 >= shard_bytes:  # float16 rows
                flush(episode + 1)
            if episode % 100 == 0:
                progress(f"episode {episode}/{len(lengths)}")
    if buffer:
        flush(len(lengths))
    rows = sum(s["rows"] for s in shards)
    if rows != sum(lengths):
        raise RuntimeError(f"encoded {rows} frames, expected {sum(lengths)}")
    token_shape = np.load(tmp / shards[0]["file"], mmap_mode="r").shape[1:]
    autocast = str(autocast_dtype).removeprefix("torch.") if autocast_dtype else None
    return {"shape": [rows, *token_shape], "max_abs": peak, "shards": shards, "autocast": autocast}


def check_feature_caches(datasets: Iterable[Any], cfg: Any, encoder: Any) -> list[dict[str, Any]]:
    """Check every feature cache ``datasets`` read against the run whose config is ``cfg``
    and whose observation encoder is ``encoder`` (its ``visual`` part, or itself): the
    backbone identity and the frame transform must match (:func:`check_feature_meta`), and a
    precision other than ``training.mixed_precision`` is logged. Returns the caches' records
    (empty without feature caches). Call it once the encoder holds the weights it will
    train or probe with, after any checkpoint is loaded."""
    metas = [m for d in datasets for m in getattr(d, "feature_metas", [])]
    transform = OmegaConf.select(cfg, "dataset.transform")
    transform_cfg: Any = (
        None if transform is None else OmegaConf.to_container(transform, resolve=True)
    )
    precision = OmegaConf.select(cfg, "training.mixed_precision", default="no") or "no"
    identity = cache_identity(getattr(encoder, "visual", encoder)) if metas else None
    for meta in metas:
        check_feature_meta(meta, identity=identity, transform=transform_cfg)
        if meta.get("mixed_precision") != precision:
            log.warning(
                "the feature cache of split %s was encoded under %s, the run uses %s",
                meta.get("split"),
                meta.get("mixed_precision"),
                precision,
            )
    return metas


def require_frames(datasets: Iterable[Any], trainer: str) -> None:
    """Refuse datasets whose items lack frames (frozen features without a frame cache) to
    ``trainer``, which needs the frames themselves."""
    if not all(getattr(d, "serves_frames", True) for d in datasets):
        raise ValueError(
            f"the {trainer} needs frames, but the dataset serves frozen features only; add a "
            "frame cache (+dataset.frame_cache=true) to serve both, or drop "
            "+dataset.frozen_features"
        )


def cache_identity(encoder: Any) -> dict[str, Any]:
    """What a feature cache ``encoder`` reads must have been built with
    (``encoder.cache_identity()``); refused for an encoder without a frozen part."""
    if not hasattr(encoder, "cache_identity"):
        raise ValueError(
            f"{type(encoder).__name__} has no frozen part whose features a cache could hold"
        )
    return encoder.cache_identity()


def check_feature_meta(
    meta: Mapping[str, Any], *, identity: Mapping[str, Any] | None, transform: Any
) -> None:
    """Refuse a cache built with another backbone (``identity``, :func:`cache_identity`)
    or another frame transform (resolved config, a plain container) than the run's."""
    expected = {"encoder": identity, "transform": transform}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"the feature cache's {key} differs from the run's:\n"
                f"  cache: {meta.get(key)}\n  run:   {value}\n"
                "rebuild the cache with scripts/build_cache.py features"
            )


__all__ = [
    "FORMAT",
    "CachedVisualObs",
    "FeatureCache",
    "cache_identity",
    "check_feature_caches",
    "check_feature_meta",
    "feature_cache_dir",
    "require_frames",
    "write_feature_cache",
]
