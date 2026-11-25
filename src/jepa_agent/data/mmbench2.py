"""Raw mmbench2 collections (ManiSkill, OGBench point mazes): one regime per directory.

::

    <raw_root>/<regime>/<task>.pt        TensorDict [N]: obs (N, 128), action (N, 16),
                                         reward (N,), terminated (N,), episode (N,)
    <raw_root>/<regime>/<task>-<i>.png   224-px-tall strips of consecutive frames, i = 0, 1, ...

Row ``t`` of an episode is frame ``t``; ``action[t]`` / ``reward[t]`` belong to the
transition *into* frame ``t`` (NaN at ``t = 0``). A held-out tree with the same
regimes may sit under a second root (``val_root``); its regimes are appended as
``val-<regime>`` splits so a single collection carries train and validation
episodes, one split dataset per regime.

:func:`convert_mmbench2` writes a collection (:mod:`jepa_agent.data.collection`,
LeRobot v3.0 split datasets) with actions flipped to *outgoing*; the
per-env converters add the task-name mapping and the CLI. The task's real widths
come from the env's task table, and a width the data contradicts fails here,
before anything is written. ``tensordict`` is needed to unpickle the raw files
(``uv sync --extra data-mmbench2``).
"""

import argparse
import logging
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from jepa_agent.data.collection import SCRIPTED_SPLITS, CollectionSpec, CollectionWriter, Episode

log = logging.getLogger(__name__)

IMAGE_SIZE = 224
RAW_KEYS = ("obs", "action", "reward", "episode")
DEFAULT_REGIMES = ("expert", "holdout", "mixed-a", "mixed-b", "zeros")


def load_raw(regime_dir: Path, task: str) -> dict[str, torch.Tensor]:
    path = regime_dir / f"{task}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = torch.load(path, weights_only=False, map_location="cpu")  # TensorDict or dict
    missing = [k for k in RAW_KEYS if k not in raw]
    if missing:
        raise KeyError(f"{path}: missing {missing}; has {sorted(raw.keys())}")
    return {k: torch.as_tensor(raw[k]).clone() for k in RAW_KEYS}


def read_strips(regime_dir: Path, task: str, expected_frames: int) -> torch.Tensor:
    """Decode ``<task>-<i>.png`` strips into ``(N, H, H, 3)`` uint8, in strip order."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # a 200-episode strip is ~200M pixels
    tiles = []
    i = 0
    while (path := regime_dir / f"{task}-{i}.png").exists():
        arr = np.asarray(Image.open(path).convert("RGB"))
        h, w, _ = arr.shape
        if w % h:
            raise ValueError(f"{path}: width {w} is not a multiple of height {h}")
        tiles.append(arr.reshape(h, w // h, h, 3).transpose(1, 0, 2, 3))
        i += 1
    if not tiles:
        raise FileNotFoundError(f"no {task}-<i>.png strips in {regime_dir}")
    frames = np.ascontiguousarray(np.concatenate(tiles))
    if len(frames) != expected_frames:
        raise ValueError(
            f"{regime_dir}/{task}: {len(frames)} strip frames but {expected_frames} rows"
        )
    if frames.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"{regime_dir}/{task}: frames are {frames.shape[1:]}, expected 224x224x3")
    return torch.from_numpy(frames)


def episode_lengths(episode: torch.Tensor) -> torch.Tensor:
    """Row counts per episode; rows must be grouped and ordered by episode."""
    diffs = torch.diff(episode)
    if len(episode) and not bool(((diffs == 0) | (diffs == 1)).all()):
        raise ValueError("episode column is not contiguous/ordered")
    _, counts = torch.unique_consecutive(episode, return_counts=True)
    return counts.to(torch.int64)


def to_outgoing(action_in: torch.Tensor) -> torch.Tensor:
    """Incoming (NaN at t=0) -> outgoing (last real step zero), per episode."""
    if not bool(torch.isnan(action_in[0]).all()):
        raise ValueError("expected the NaN dummy action at t=0 of every episode")
    if bool(torch.isnan(action_in[1:]).any()):
        raise ValueError("NaN action inside an episode")
    out = torch.zeros_like(action_in)
    out[:-1] = action_in[1:]
    return out


def check_widths(
    spec: CollectionSpec, env_name: str, split: str, raw: Mapping[str, torch.Tensor]
) -> None:
    """Fail before any strip is decoded when the declared widths disagree with the data."""
    live_state = int((raw["obs"].abs().amax(dim=0) > 0).nonzero().max().item()) + 1
    if live_state > spec.state_dim:
        raise ValueError(
            f"{env_name}/{split}: state columns live up to {live_state} but the "
            f"layout is {spec.state_dim} wide"
        )
    if split.removeprefix("val-") in SCRIPTED_SPLITS:
        tail = torch.nan_to_num(raw["action"][:, spec.action_dim :])
        live = (tail.abs().amax(dim=0) > 1e-8).nonzero().flatten()
        if live.numel():
            dims = (live + spec.action_dim).tolist()
            raise ValueError(
                f"{env_name}: the {split!r} split drives action dims {dims} beyond "
                f"the declared width {spec.action_dim}; the real action dim is at least "
                f"{dims[-1] + 1}."
            )


def regime_episodes(
    raw: Mapping[str, torch.Tensor], frames: torch.Tensor, lengths: torch.Tensor
) -> Iterator[Episode]:
    start = 0
    for n in lengths.tolist():
        sl = slice(start, start + n)
        yield Episode(
            states=raw["obs"][sl].float(),
            actions=to_outgoing(raw["action"][sl].float()),
            rewards=torch.nan_to_num(raw["reward"][sl].float()),
            frames=frames[sl],
        )
        start += n


def convert_mmbench2(
    spec: CollectionSpec,
    env_name: str,
    raw_root: Path,
    task: str,
    regimes: Sequence[str],
    out: Path,
    val_root: Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Concatenate ``regimes`` (in this order; it fixes the episode numbering), then
    ``val_root``'s regimes as ``val-<regime>``, into the collection at ``out``. An
    existing collection there is replaced only with ``overwrite``, once the new one is
    complete; ``out`` may not overlap the raw roots."""
    # the roots and every regime folder read, resolved: a regime linked in from the
    # output would otherwise be read, then deleted with the output it replaces
    roots = [raw_root] if val_root is None else [raw_root, val_root]
    folders = [root / regime for root in roots for regime in regimes]
    inputs = [
        *roots,
        *(folder.resolve() for folder in folders),
        *(f.resolve() for folder in folders if folder.is_dir() for f in folder.rglob("*")),
    ]
    writer = CollectionWriter(spec, env_name, out, overwrite=overwrite, inputs=inputs)

    def add(split: str, regime_dir: Path) -> None:
        raw = load_raw(regime_dir, task)
        check_widths(spec, env_name, split, raw)
        frames = read_strips(regime_dir, task, expected_frames=len(raw["episode"]))
        lengths = episode_lengths(raw["episode"])
        source = {"path": str(regime_dir / f"{task}.pt"), "n_rows": len(raw["episode"])}
        writer.add_split(split, regime_episodes(raw, frames, lengths), source)

    try:
        for regime in regimes:
            add(regime, raw_root / regime)
        if val_root is not None:
            for regime in regimes:
                add(f"val-{regime}", val_root / regime)
        return writer.write(task)
    except BaseException:
        writer.discard()  # the frames staged so far
        raise


def arg_parser(description: str, example_task: str) -> argparse.ArgumentParser:
    """The converter CLI shared by the per-env ``main`` functions."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw_root", type=Path, required=True, help="directory holding the regime dirs")
    p.add_argument("--task", required=True, help=f"mmbench2 task name, e.g. {example_task}")
    p.add_argument(
        "--regimes",
        nargs="+",
        default=list(DEFAULT_REGIMES),
        help="regime dirs to concatenate, in this order (it fixes the episode numbering)",
    )
    p.add_argument(
        "--val_root",
        type=Path,
        default=None,
        help="second root with the same regimes, appended as val-<regime> splits",
    )
    p.add_argument("--out", type=Path, required=True, help="collection directory to write")
    p.add_argument("--overwrite", action="store_true")
    return p
