"""The per-process decoder cache hands freed decoder memory back every few evictions."""

import gc
import weakref
from pathlib import Path

import pytest

pytest.importorskip("torch")  # jepa_agent.data imports torch

from jepa_agent.data import video_io


class _FakeDecoder:
    def __init__(self, path: str, **kwargs) -> None:
        self.path = path


@pytest.fixture
def cache(monkeypatch):
    trims: list[int] = []
    monkeypatch.setattr(video_io, "video_decoder_cls", lambda: _FakeDecoder)
    monkeypatch.setattr(video_io, "_DECODERS", type(video_io._DECODERS)())
    monkeypatch.setattr(video_io, "_DECODER_CACHE_SIZE", 2)
    monkeypatch.setattr(video_io, "_TRIM_EVERY", 2)
    monkeypatch.setattr(video_io, "_evictions", 0)
    monkeypatch.setattr(video_io, "release_freed_memory", lambda: trims.append(1))
    return trims


def test_hits_and_fills_do_not_trim(cache):
    a = video_io.get_video_decoder("a.mp4")
    video_io.get_video_decoder("b.mp4")
    assert video_io.get_video_decoder("a.mp4") is a
    assert cache == []


def test_trims_every_nth_eviction(cache):
    video_io.get_video_decoder("a.mp4")
    video_io.get_video_decoder("b.mp4")
    video_io.get_video_decoder("c.mp4")  # evicts a
    assert [k[1] for k in video_io._DECODERS] == ["b.mp4", "c.mp4"]
    assert cache == []
    video_io.get_video_decoder("a.mp4")  # evicts b: second eviction trims
    assert cache == [1]
    video_io.get_video_decoder("b.mp4")
    video_io.get_video_decoder("c.mp4")
    assert cache == [1, 1]


def test_evicted_decoder_is_gone_when_trimmed(monkeypatch):
    monkeypatch.setattr(video_io, "video_decoder_cls", lambda: _FakeDecoder)
    monkeypatch.setattr(video_io, "_DECODERS", type(video_io._DECODERS)())
    monkeypatch.setattr(video_io, "_DECODER_CACHE_SIZE", 1)
    monkeypatch.setattr(video_io, "_TRIM_EVERY", 1)
    first = weakref.ref(video_io.get_video_decoder("a.mp4"))
    alive_at_trim: list[bool] = []
    monkeypatch.setattr(
        video_io, "release_freed_memory", lambda: alive_at_trim.append(first() is not None)
    )
    gc.disable()  # the decoder must be freed by refcount, before the trim
    try:
        video_io.get_video_decoder("b.mp4")
    finally:
        gc.enable()
    assert alive_at_trim == [False]


def test_missing_malloc_trim_is_a_no_op(monkeypatch):
    lookups: list[None] = []

    def no_libc(name):
        lookups.append(None)
        raise OSError("no C library")

    monkeypatch.setattr(video_io, "_malloc_trim", None)
    monkeypatch.setattr(video_io.ctypes, "CDLL", no_libc)
    video_io.release_freed_memory()
    assert video_io._malloc_trim is False
    video_io.release_freed_memory()
    assert len(lookups) == 1  # the missing symbol is cached


def test_release_freed_memory_is_safe_to_call():
    video_io.release_freed_memory()  # glibc trims; elsewhere a no-op
    video_io.release_freed_memory()


def test_forget_videos_drops_the_decoders_under_a_replaced_folder(cache, tmp_path):
    old = video_io.get_video_decoder(tmp_path / "render" / "a.mp4")
    kept = video_io.get_video_decoder(tmp_path / "source" / "b.mp4")
    video_io.forget_videos(tmp_path / "render")
    assert video_io.get_video_decoder(tmp_path / "render" / "a.mp4") is not old
    assert video_io.get_video_decoder(tmp_path / "source" / "b.mp4") is kept


def test_convert_staged_forgets_the_videos_of_an_output_already_removed(monkeypatch, tmp_path):
    from jepa_agent.data import lerobot

    forgotten: list[Path] = []
    monkeypatch.setattr(lerobot, "forget_videos", forgotten.append)
    monkeypatch.setattr(
        lerobot, "convert_frames", lambda staging, out, **kw: out.mkdir(parents=True) or {}
    )
    (tmp_path / "raw").mkdir()
    lerobot.convert_staged(tmp_path / "raw", tmp_path / "out")  # out does not exist
    assert forgotten == [tmp_path / "out"]
