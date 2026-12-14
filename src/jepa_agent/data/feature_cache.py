"""Frozen features: the output of an encoder's frozen part, cached per split.

An encoder whose backbone never trains (DINO-WM's frozen DINOv2, also under a trainable
projector) spends most of a run's data loading decoding video and much of its forward pass
re-encoding the same frames. A feature cache runs the frozen part once over every frame;
training then reads its output, the *frozen features*, under the ``frozen_features``
observation key, skips the backbone, and still trains whatever follows it
(:meth:`~jepa_agent.models.encoders.DinoV2Encoder.encode_frozen`). The checkpoint holds the
whole encoder, so planning encodes pixels as before.

A cache sits beside the split it encodes, at ``<split>/.frozen_features/<name>/``, hidden so
that ``ja data verify`` and ``ja data push`` leave it out of the collection:

- ``tokens-NNNNN.npy``: every valid frame's frozen features, the split's episodes in order,
  ``(rows, tokens, dim)`` float16, in shards of consecutive rows of about ``shard_bytes``
  each (an episode may span two), read with positional reads
  (:class:`~jepa_agent.data.cache_io.NpyRows`);
- ``meta.json``: what produced it: the backbone's identity, the frame transform, the
  precision it was encoded at, the episode lengths and fingerprint, the row count and
  the shape of one row, and each shard's file, first row and row count.

Build one with ``python -m jepa_agent.data.build_cache features``; a dataset reads it with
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
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from jepa_agent.data.cache_io import (
    BuildGuard,
    NpyRows,
    NpyWriter,
    building,
    episode_rows,
    read_meta,
)
from jepa_agent.data.visual_obs import VisualObs, finish_frames, require_one_camera

log = logging.getLogger(__name__)

FORMAT = "jepa-agent/feature-cache/v2"
META = "meta.json"
#: the autocast dtype of each ``training.mixed_precision`` that has one
AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16}
_TOKEN_DTYPE = np.dtype(np.float16)
_FP16_MAX = float(np.finfo(np.float16).max)


def feature_cache_dir(split: str | Path, name: str) -> Path:
    """Where the cache ``name`` of one split lives. ``name`` is one folder name: a rebuild
    removes the folder it names, so ``..`` or a path would reach outside the caches, and
    the leftovers of killed builds are found by pattern, so a glob character could match
    another cache's."""
    if (
        not name
        or name.startswith(".")  # hidden names are the build's own (.<name>.tmp-*, .lock)
        or Path(name).name != name
        or "\\" in name
        or set(name) & set("*?[]")
    ):
        raise ValueError(f"a feature cache name is one folder name without */?/[ ], got {name!r}")
    return Path(split) / ".frozen_features" / name


@dataclass
class FeatureCache:
    """One split's cache."""

    root: Path
    meta: dict[str, Any]
    offsets: np.ndarray  # first row of every episode, then the total
    shard_starts: np.ndarray  # first row of every shard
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
                "build it with python -m jepa_agent.data.build_cache features"
            )
        meta = read_meta(
            meta_path, FORMAT, ("episode_lengths", "shape", "shards", "encoder", "transform")
        )
        if any(not {"file", "first_row", "rows"} <= set(s) for s in meta["shards"]):
            raise ValueError(f"{root}: a shard record lacks file, first_row or rows; rebuild it")
        if (
            list(meta["episode_lengths"]) != [int(n) for n in valid_counts]
            or meta.get("episodes_sha256") != fingerprint
        ):
            raise ValueError(f"{root} was built from other episodes than {split} holds")
        offsets = np.concatenate([[0], np.cumsum(meta["episode_lengths"])]).astype(np.int64)
        starts = np.asarray([s["first_row"] for s in meta["shards"]], dtype=np.int64)
        counts = np.asarray([s["rows"] for s in meta["shards"]], dtype=np.int64)
        stops = starts + counts
        if (
            not len(starts)
            or starts[0] != 0
            or (counts < 1).any()
            or (starts[1:] != stops[:-1]).any()
            or stops[-1] != offsets[-1]
        ):
            spans = [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]
            raise ValueError(
                f"{root}: its shards hold the rows {spans}, not rows 0 to {offsets[-1]} in turn"
            )
        guard = BuildGuard(meta_path, meta.get("build_id"))
        shards = [
            NpyRows(root / s["file"], tuple(meta["shape"]), _TOKEN_DTYPE, guard, int(s["rows"]))
            for s in meta["shards"]
        ]
        return cls(root=root, meta=meta, offsets=offsets, shard_starts=starts, _shards=shards)

    def verify(self) -> None:
        """Check that every token shard holds all its rows (:meth:`NpyRows.verify`)."""
        for shard in self._shards:
            shard.verify()

    def rows(self, episode: int, frames: list[int]) -> torch.Tensor:
        """The frozen features of ``frames`` of ``episode``: float16 ``(frames, tokens, dim)``,
        read from each shard that holds some of them."""
        rows = episode_rows(self.offsets, episode, frames)  # in the whole split
        shard = np.searchsorted(self.shard_starts, rows, side="right") - 1
        held = np.unique(shard)
        if len(held) == 1:  # the usual case: one read, no copy
            k = int(held[0])
            return torch.from_numpy(self._shards[k].read(rows - self.shard_starts[k]))
        out = np.empty((len(rows), *self.meta["shape"]), dtype=_TOKEN_DTYPE)
        for k in held:
            mine = shard == k
            out[mine] = self._shards[k].read(rows[mine] - self.shard_starts[k])
        return torch.from_numpy(out)


class _Chunks(torch.utils.data.Dataset):
    """Every episode of one split ``reader`` of ``dataset``, in the split's order, as
    chunks of at most ``chunk`` frames served raw (``load_raw_frames``: uint8
    ``(t, H, W, C)``), so a DataLoader reads or decodes them in parallel workers and
    passes a quarter of the bytes float frames would take; the encoder's side finishes
    them on its device, as a training loop does."""

    def __init__(self, dataset: VisualObs, reader: Any, chunk: int) -> None:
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
        return self.dataset.load_raw_frames(self.indices[episode], range(lo, hi))


def write_feature_cache(
    dataset: VisualObs,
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
    skip_if: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = print,
) -> Path | None:
    """Encode every valid frame of the split ``reader`` (one of ``dataset.readers``), as
    ``dataset`` serves it, with the frozen part of ``encoder`` and write the cache to
    ``out``; ``meta`` adds fields to its ``meta.json``, among them ``transform``, the config
    of the dataset's frame transform, which a run's must equal (none unless given).

    ``encoder`` is the model's visual encoder (a
    :class:`~jepa_agent.models.encoders.DinoV2Encoder` or a subclass): its
    ``frozen_features`` map ``(1, t, C, H, W)`` frames to ``(1, t, tokens, dim)`` frozen
    features. Loader workers read the frames raw, and the frames are scaled, transformed
    and encoded on ``device``, under ``autocast_dtype`` on CUDA, as training does. The
    features go to disk as they are encoded, a chunk at a time, so neither the device nor
    the host holds more than ``batch_frames`` of them however long an episode is. The
    cache is built beside ``out`` and swapped in
    (:func:`~jepa_agent.data.cache_io.building`, which also takes ``overwrite`` and
    ``skip_if``), so an interrupted or concurrent build leaves no cache that looks
    finished. Returns ``out``, or None when ``skip_if`` found the cache valid and nothing
    was built.
    """
    identity = cache_identity(encoder)  # an encoder without a frozen part fails here
    require_one_camera(dataset)
    chunks = _Chunks(dataset, reader, batch_frames)
    if not sum(chunks.lengths):
        raise ValueError(f"{reader.root} has no frames to encode")
    on_cuda = torch.device(device).type == "cuda"
    cast = autocast_dtype if on_cuda else None  # a CPU build runs in float32
    with building(out, overwrite=overwrite, skip_if=skip_if, collection=reader.root.parent) as tmp:
        if tmp is None:
            return None
        encoded = _encode(
            chunks,
            encoder.to(device).eval(),
            tmp,
            transform=dataset.transform,
            device=device,
            autocast_dtype=cast,
            num_workers=num_workers,
            shard_bytes=shard_bytes,
            progress=progress,
        )
        record = {
            "transform": None,  # no frame transform, unless meta names one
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
            "mixed_precision": next((k for k, v in AUTOCAST.items() if v == cast), "no"),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (tmp / META).write_text(json.dumps(record, indent=1))
    return out


def _encode(
    chunks: _Chunks,
    encoder: Any,
    tmp: Path,
    *,
    transform: Callable | None,
    device: str | torch.device,
    autocast_dtype: torch.dtype | None,
    num_workers: int,
    shard_bytes: float,
    progress: Callable[[str], None],
) -> dict[str, Any]:
    """Encode ``chunks`` into float16 token shards in ``tmp``, each about ``shard_bytes``
    of consecutive rows, under ``autocast_dtype`` when given; returns the shards and what
    the encoding measured. Reports progress every twentieth of the frames, and at the end."""
    total = sum(chunks.lengths)
    on_cuda = torch.device(device).type == "cuda"
    loader = torch.utils.data.DataLoader(
        chunks, batch_size=None, num_workers=num_workers, pin_memory=on_cuda
    )
    cast = torch.autocast("cuda", dtype=autocast_dtype) if autocast_dtype else nullcontext()
    shards: list[dict[str, Any]] = []
    shard: NpyWriter | None = None  # the shard being filled
    done, peak, report_at = 0, 0.0, 0
    row_shape: list[int] = []  # (tokens, dim), from the first encoded chunk
    with torch.inference_mode(), ExitStack() as files:
        for (episode, _lo, _hi), raw in zip(chunks.items, loader, strict=True):
            frames = raw.to(device, non_blocking=True).permute(0, 3, 1, 2)
            if not row_shape and transform is not None:  # once, on the first frame
                _require_per_frame_transform(frames[:1], transform)
            x = finish_frames(frames, transform)[None]  # as a training step finishes them
            with cast:
                z = encoder.frozen_features(x)[0].float()  # (t, tokens, dim)
            if not torch.isfinite(z).all():
                raise ValueError(f"episode {episode} encodes to non-finite features")
            peak = max(peak, float(z.abs().max()))
            if peak > _FP16_MAX:
                raise ValueError(f"features reach {peak}, beyond float16's range")
            rows = z.cpu().numpy().astype(np.float16)
            while len(rows):  # into the current shard, and the next once it is full
                if shard is None:
                    count = min(max(int(shard_bytes // rows[0].nbytes), 1), total - done)
                    name = f"tokens-{len(shards):05d}.npy"
                    shard = files.enter_context(
                        NpyWriter(tmp / name, count, rows.shape[1:], _TOKEN_DTYPE)
                    )
                    shards.append({"file": name, "first_row": done, "rows": count})
                    row_shape = [int(v) for v in rows.shape[1:]]
                take = min(len(rows), shard.rows - shard.written)
                shard.write(rows[:take])
                rows, done = rows[take:], done + take
                if shard.written == shard.rows:
                    shard.close()
                    shard = None
            if done >= report_at or done == total:
                progress(f"{done}/{total} frames")
                report_at = done + max(total // 20, 1)
    if done != total or shard is not None:
        raise RuntimeError(f"encoded {done} frames, expected {total}")
    return {"rows": total, "shape": row_shape, "max_abs": peak, "shards": shards}


def _require_per_frame_transform(frame: torch.Tensor, transform: Callable) -> None:
    """Refuse a transform a feature cache cannot hold: a random one (the cache would keep
    one draw of it for every epoch) or one that depends on the other frames it is given
    (a build transforms chunks of frames, a training step one item's). Probed on fixed
    noise of ``frame``'s shape (a real frame can be blank, and a blank frame flipped or
    cropped looks the same): under 16 seeds (a coin flip passes them all with chance
    2**-15), and for two frames together against each alone, without touching the
    caller's random state."""
    gen = torch.Generator().manual_seed(0)
    noise = torch.randint(0, 256, (2, *frame.shape[1:]), generator=gen)
    pair = noise.to(dtype=frame.dtype, device=frame.device)
    with torch.random.fork_rng(devices=[pair.device] if pair.is_cuda else []):
        draws = []
        for seed in range(16):
            torch.manual_seed(seed)
            draws.append(finish_frames(pair[:1], transform))
        together = finish_frames(pair, transform)
        alone = torch.cat([finish_frames(pair[k : k + 1], transform) for k in range(2)])
    if any(not torch.equal(draws[0], d) for d in draws[1:]):
        raise ValueError(
            "the dataset's frame transform is random, and a feature cache would keep one "
            "draw of it for every epoch; train on frames instead"
        )
    if together.shape != alone.shape or not torch.allclose(together, alone, atol=1e-6):
        raise ValueError(
            "the dataset's frame transform depends on the other frames it is given, and a "
            "feature cache is built from chunks of frames; train on frames instead"
        )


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
                "rebuild the cache with python -m jepa_agent.data.build_cache features"
            )


__all__ = [
    "AUTOCAST",
    "FORMAT",
    "FeatureCache",
    "cache_identity",
    "check_feature_caches",
    "check_feature_meta",
    "feature_cache_dir",
    "write_feature_cache",
]
