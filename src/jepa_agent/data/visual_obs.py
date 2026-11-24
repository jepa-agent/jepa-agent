"""Visual observations of a dataset whose episodes live in LeRobot splits: frames decoded
from the video or read from a frame cache (:mod:`jepa_agent.data.frame_cache`), and the
frozen features of a feature cache (:mod:`jepa_agent.data.feature_cache`), served through
one mixin, :class:`VisualObs`, by every dataset over such splits."""

from collections.abc import Callable, Iterable
from typing import Any

import torch

from jepa_agent.models.base import FROZEN_FEATURES


def finish_frames(frames: torch.Tensor, transform: Callable | None) -> torch.Tensor:
    """uint8 frames ``(..., C, H, W)`` scaled to ``[0, 1]`` and transformed, on their device.
    Transforms take ``(N, C, H, W)``: one item's frames (``(T, C, H, W)``) go through in one
    call, and a batch ``(B, T, C, H, W)`` item by item, so a random transform draws once
    per item, as it does when each item is finished on its own."""
    visual = frames / 255.0
    if transform is None:
        return visual
    if visual.ndim <= 4:  # one frame, or one item's frames
        out = transform(visual.reshape(-1, *visual.shape[-3:]))
        return out.reshape(*visual.shape[:-3], *out.shape[-3:])
    items = visual.reshape(visual.shape[0], -1, *visual.shape[-3:])
    done = torch.stack([transform(item) for item in items])
    return done.reshape(*visual.shape[:-3], *done.shape[-3:])


class VisualObs:
    """Visual observations of a dataset whose episodes live in LeRobot splits
    (``readers``). Frames come under ``visual`` and the frozen features of a feature cache
    under ``frozen_features``: frames only without a feature cache, features only with one,
    and both with a feature cache and a frame cache, read from the two caches. A dataset
    supplies ``readers`` and ``transform``; one over several splits also overrides
    :meth:`_reader_episode`, and one that stacks other cameras' frames
    :meth:`load_raw_frames` and :attr:`other_view_readers`.

    With ``frames_uint8`` set, ``visual`` holds the raw frames, uint8 ``(T, C, H, W)``, and
    whoever reads them finishes them with :func:`finish_frames`: a training loop sets it in
    its loader workers and finishes each batch on the GPU, a quarter of the bytes to pass
    between processes and copy to the device."""

    readers: list[Any]
    transform: Callable | None
    frames_uint8: bool = False

    def attach_caches(self, *, frame_cache: bool, frozen_features: str | None) -> None:
        """Read the frames from the frame cache of every split they come from
        (:attr:`frame_readers`), and/or every loaded split's feature cache
        ``frozen_features``. A split ``n_rollout`` leaves out needs no cache, nor does one
        whose own camera the views leave out. A dataset calls it once its splits are
        validated and its episodes chosen."""
        if frozen_features is not None:
            require_one_camera(self)
            for reader in self.loaded_readers:
                reader.attach_feature_cache(frozen_features)
        if frame_cache:
            for reader in self.frame_readers:
                reader.attach_frame_cache()

    @property
    def loaded_readers(self) -> list[Any]:
        """The splits the dataset reads episodes from: every one of ``readers``, unless a
        dataset over several leaves some out."""
        return list(self.readers)

    @property
    def frame_readers(self) -> list[Any]:
        """The splits :meth:`load_raw_frames` reads frames from: the loaded ones, unless
        the dataset reads camera views."""
        return self.loaded_readers

    @property
    def other_view_readers(self) -> list[Any]:
        """The splits of cameras other than the splits' own whose frames items stack on
        the channel axis: none unless the dataset reads several views."""
        return []

    def _reader_episode(self, idx: int) -> tuple[Any, int]:
        """The split and the episode in it that item ``idx`` is: for a dataset over one
        split, its episode ``idx``."""
        return self.readers[0], idx

    def load_raw_frames(self, episode_idx: int, frame_indices: Any) -> torch.Tensor:
        """The frames of one episode at ``frame_indices`` (only those are decoded or
        read), uint8 ``(T, H, W, C)``."""
        reader, episode = self._reader_episode(episode_idx)
        return reader.frames(episode, list(frame_indices))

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

    @property
    def cache_records(self) -> list[dict[str, Any]]:
        """Which builds of which caches the items are read from, one entry per split with
        a cache attached (a run records them beside the data it trained on); empty without
        caches."""
        records = []
        for reader in [*self.readers, *self.other_view_readers]:
            record: dict[str, Any] = {}
            if reader.frame_cache is not None:
                record["frame_cache"] = reader.frame_cache.meta.get("build_id")
            if reader.feature_cache is not None:
                record["feature_cache"] = {
                    "name": reader.feature_cache.root.name,
                    "build_id": reader.feature_cache.meta.get("build_id"),
                }
            if record:
                records.append({"split": str(reader.root), **record})
        return records


def require_frames(datasets: Iterable[Any], reason: str, *, features: bool = True) -> None:
    """Refuse ``datasets`` whose items lack frames (frozen features with no frame cache
    beside them) to a reader that needs the frames, ``reason`` saying why; with
    ``features=False``, a reader that cannot use frozen features, refuse any that read
    them at all."""
    datasets = list(datasets)
    if not features and any(getattr(d, "feature_metas", []) for d in datasets):
        raise ValueError(
            f"{reason} and no frozen features, but the dataset reads a feature cache; drop "
            "+dataset.frozen_features (+dataset.frame_cache=true serves the frames)"
        )
    if not all(getattr(d, "serves_frames", True) for d in datasets):
        raise ValueError(
            f"{reason}, but the dataset serves frozen features without frames; add a frame "
            "cache (+dataset.frame_cache=true) to serve both, or drop +dataset.frozen_features"
        )


def require_one_camera(dataset: Any) -> None:
    """Refuse a feature cache to a dataset that stacks other cameras' frames
    (:attr:`VisualObs.other_view_readers`): a feature cache holds the frozen features of
    one camera, the one its split records."""
    others = getattr(dataset, "other_view_readers", [])
    if others:
        raise ValueError(
            "a feature cache holds one camera's frozen features, but the dataset stacks the "
            f"cameras of {', '.join(str(r.root) for r in others)} too; read it without views, "
            "or train on frames (a frame cache serves every view)"
        )
