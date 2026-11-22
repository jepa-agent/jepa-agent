"""A frozen visual encoder's latents, cached per split and read in place of the video frames.

A world model whose visual backbone never trains (DINO-WM's frozen DINOv2, also under a
trainable projector) spends most of its data loading decoding video and much of its forward
pass re-encoding the same frames. A cache encodes every frame once; training then reads the
latents, the backbone is skipped, and a projector still trains on them
(:meth:`~jepa_agent.models.encoders.DinoV2Encoder.encode_cached`). The checkpoint holds the
whole encoder, so planning encodes pixels as before.

A cache sits beside the split it encodes, at ``<split>/.latents/<name>/``, hidden so that
``ja data verify`` and ``ja data push`` leave it out of the collection; a cache goes to the
Hub in a dataset repo of its own:

- ``tokens-NNNNN.npy``: every valid frame's latent, the split's episodes in order, split
  into shards of whole episodes (a few GB each, so a cache uploads to the Hub file by
  file), ``(frames, tokens, dim)`` float16, read with positional reads
  (:class:`~jepa_agent.data.frame_cache.NpyRows`);
- ``meta.json``: what produced it: the backbone's identity, the frame transform, the
  autocast precision, the episode lengths and fingerprint, and the shards.

Build one with ``scripts/build_cache.py latents``; a dataset reads it with
``latents=<name>`` (:meth:`~jepa_agent.data.lerobot.LeRobotV3Reader.attach_latents`).
:meth:`LatentCache.open` refuses a cache built from other episodes than the split holds, and
:func:`check_latent_meta` one whose backbone or transform differ from the training run's.
"""

import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.frame_cache import NpyRows, building, episode_rows
from jepa_agent.models.base import VISUAL_LATENT

FORMAT = "jepa-agent/latent-cache/v1"
META = "meta.json"
_FP16_MAX = float(np.finfo(np.float16).max)
_TOKEN_DTYPE = np.dtype(np.float16)


def cache_dir(split: str | Path, name: str) -> Path:
    """Where the cache ``name`` of one split lives."""
    return Path(split) / ".latents" / name


@dataclass
class LatentCache:
    """One split's cache."""

    root: Path
    meta: dict[str, Any]
    offsets: np.ndarray  # first row of every episode, then the total
    shard_first: np.ndarray  # first episode of every shard
    _shards: list[NpyRows] = field(repr=False)

    @classmethod
    def open(
        cls, split: str | Path, name: str, valid_counts: list[int], fingerprint: str
    ) -> "LatentCache":
        root = cache_dir(split, name)
        meta_path = root / META
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"no latent cache {name!r} at {root}; build it with scripts/build_cache.py latents"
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
        shards = [NpyRows(root / s["file"], token_shape, _TOKEN_DTYPE) for s in meta["shards"]]
        return cls(root=root, meta=meta, offsets=offsets, shard_first=shard_first, _shards=shards)

    def rows(self, episode: int, frames: list[int]) -> torch.Tensor:
        """The cached latents of ``frames`` of ``episode``: float16 ``(frames, tokens, dim)``."""
        rows = episode_rows(self.offsets, episode, frames)  # in the whole split
        k = int(np.searchsorted(self.shard_first, episode, side="right")) - 1
        first_row = self.offsets[self.shard_first[k]]  # the shard's first row in the split
        return torch.from_numpy(self._shards[k].read(rows - first_row))


class CachedVisualObs:
    """Visual observations of a dataset whose episodes live in LeRobot splits
    (``readers``): decoded frames under ``visual``, or, when the episode's split has a
    latent cache attached, its cached tokens under ``visual_latent``. A dataset supplies
    ``readers`` and ``load_visual_frames``; one over several splits also overrides
    :meth:`_reader_episode`."""

    readers: list[Any]

    def attach_caches(self, *, frame_cache: bool, latents: str | None) -> None:
        """Read every split's frames from its frame cache, and/or its latent cache
        ``latents`` in place of frames."""
        for reader in self.readers:
            if frame_cache:
                reader.attach_frame_cache()
            if latents is not None:
                reader.attach_latents(latents)

    def _reader_episode(self, idx: int) -> tuple[Any, int]:
        """The split and the episode in it that item ``idx`` is: for a dataset over one
        split, its episode ``idx``."""
        return self.readers[0], idx

    def load_visual_frames(self, episode_idx: int, frame_indices: Any) -> torch.Tensor:
        raise NotImplementedError

    def load_visual_obs(self, episode_idx: int, frame_indices: Any) -> dict[str, torch.Tensor]:
        """``{"visual": frames}``, or ``{"visual_latent": cached latents}`` with a cache."""
        reader, episode = self._reader_episode(episode_idx)
        if reader.latent_cache is None:
            return {"visual": self.load_visual_frames(episode_idx, frame_indices)}
        return {VISUAL_LATENT: reader.latent_cache.rows(episode, list(frame_indices))}

    @property
    def latent_metas(self) -> list[dict[str, Any]]:
        """The records of the attached latent caches, one per split; empty without them."""
        return [r.latent_cache.meta for r in self.readers if r.latent_cache is not None]


class _Episodes(torch.utils.data.Dataset):
    """Every episode of one split ``reader`` of ``dataset``, whole and in the split's
    order, as the dataset serves its frames (``load_visual_frames``: decoded, scaled,
    transformed), so a DataLoader prepares them in parallel workers."""

    def __init__(self, dataset: CachedVisualObs, reader: Any) -> None:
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

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, e: int) -> torch.Tensor:
        return self.dataset.load_visual_frames(self.indices[e], range(self.lengths[e]))


def write_latent_cache(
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
    log: Callable[[str], None] = print,
) -> Path:
    """Encode every valid frame of the split ``reader`` (one of ``dataset.readers``), as
    ``dataset`` serves it, with the frozen backbone of ``encoder`` and write the cache to
    ``out``.

    ``encoder`` is the model's visual encoder (a
    :class:`~jepa_agent.models.encoders.DinoV2Encoder` or a subclass): its
    ``frozen_features`` map ``(1, t, C, H, W)`` frames to the backbone's
    ``(1, t, tokens, dim)`` latents. Frames run under ``autocast_dtype`` on CUDA, the
    precision training encodes them at. The cache is built in a private temporary directory
    and renamed into place (:func:`~jepa_agent.data.frame_cache.building`), so an
    interrupted or concurrent build leaves no cache that looks finished.
    """
    identity = encoder.cache_identity()  # an encoder without a frozen backbone fails here
    episodes = _Episodes(dataset, reader)
    lengths = episodes.lengths
    with building(out, overwrite=overwrite) as tmp:
        _encode(
            episodes,
            encoder,
            tmp,
            device,
            autocast_dtype,
            batch_frames,
            num_workers,
            shard_bytes,
            log,
            record={
                **meta,
                "format": FORMAT,
                "encoder": identity,
                "dtype": "float16",
                "episode_lengths": lengths,
                "episodes_sha256": reader.episode_fingerprint(),
                "split": reader.sidecar.get("split", reader.root.name),
            },
        )
    return out


def _encode(
    episodes: _Episodes,
    encoder: Any,
    tmp: Path,
    device: str | torch.device,
    autocast_dtype: torch.dtype | None,
    batch_frames: int,
    num_workers: int,
    shard_bytes: float,
    log: Callable[[str], None],
    record: dict[str, Any],
) -> None:
    """Encode ``episodes`` into token shards and ``meta.json`` in ``tmp``."""
    lengths = episodes.lengths
    encoder = encoder.to(device).eval()
    on_cuda = torch.device(device).type == "cuda"
    loader = torch.utils.data.DataLoader(
        episodes, batch_size=None, num_workers=num_workers, pin_memory=on_cuda
    )
    use_autocast = autocast_dtype is not None and on_cuda
    cast = torch.autocast("cuda", dtype=autocast_dtype) if use_autocast else nullcontext()

    shards: list[dict[str, Any]] = []
    buffer: list[np.ndarray] = []  # finished episodes of the shard being filled
    first_episode, buffered = 0, 0
    peak = 0.0

    def flush(stop: int) -> None:
        nonlocal buffer, buffered, first_episode
        name = f"tokens-{len(shards):05d}.npy"
        block = np.concatenate(buffer)
        np.save(tmp / name, block)
        shards.append({"file": name, "episodes": [first_episode, stop], "rows": len(block)})
        buffer, buffered, first_episode = [], 0, stop

    with torch.inference_mode():
        for episode, frames in enumerate(loader):
            parts = []
            for lo in range(0, frames.shape[0], batch_frames):
                x = frames[lo : lo + batch_frames].to(device, non_blocking=True)[None]
                with cast:
                    parts.append(encoder.frozen_features(x)[0].float())  # (t, tokens, dim)
            z = torch.cat(parts)
            if not torch.isfinite(z).all():
                raise ValueError(f"episode {episode} encodes to non-finite latents")
            peak = max(peak, float(z.abs().max()))
            if peak > _FP16_MAX:
                raise ValueError(f"latents reach {peak}, beyond float16's range")
            buffer.append(z.cpu().numpy().astype(np.float16))
            buffered += z.shape[0]
            if buffered * z[0].numel() * 2 >= shard_bytes:  # float16 rows
                flush(episode + 1)
            if episode % 100 == 0:
                log(f"episode {episode}/{len(lengths)}")
    if buffer:
        flush(len(lengths))
    rows = sum(s["rows"] for s in shards)
    if rows != sum(lengths):
        raise RuntimeError(f"encoded {rows} frames, expected {sum(lengths)}")
    record = {
        **record,
        "shape": [rows, *np.load(tmp / shards[0]["file"], mmap_mode="r").shape[1:]],
        "max_abs": peak,
        "shards": shards,
        "autocast": str(autocast_dtype).removeprefix("torch.") if use_autocast else None,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (tmp / META).write_text(json.dumps(record, indent=1))


def require_frames(datasets: Iterable[Any], trainer: str) -> None:
    """Refuse datasets that serve cached latents (``dataset.latents``) to ``trainer``,
    which needs the frames themselves."""
    if any(getattr(d, "latent_metas", None) for d in datasets):
        raise ValueError(
            f"the {trainer} trains on frames, but the dataset serves cached latents; "
            "drop +dataset.latents (a frame cache, +dataset.frame_cache=true, still works)"
        )


def check_latent_meta(
    meta: Mapping[str, Any], *, encoder: Any, transform: Mapping[str, Any] | None
) -> None:
    """Refuse a cache built with another backbone (``encoder.cache_identity()``) or another
    frame transform (resolved config, a plain container) than the training run's."""
    if not hasattr(encoder, "cache_identity"):
        raise ValueError(
            f"{type(encoder).__name__} has no frozen backbone to replace with cached latents"
        )
    expected = {"encoder": encoder.cache_identity(), "transform": transform}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(
                f"the latent cache's {key} differs from the run's:\n"
                f"  cache: {meta.get(key)}\n  run:   {value}\n"
                "rebuild the cache with scripts/build_cache.py latents"
            )


__all__ = [
    "FORMAT",
    "CachedVisualObs",
    "LatentCache",
    "cache_dir",
    "check_latent_meta",
    "require_frames",
    "write_latent_cache",
]
