"""Convert LeWM's OGBench cube collection (``cube_single_expert.h5``) into the collection layout.

The file (Hugging Face ``quentinll/lewm-cube``: 10k expert episodes of 201 frames on
OGBench's ``cube-single-v0``) stores flat rows with per-episode offsets::

    ep_offset (E,) int64, ep_len (E,) int32      row range of each episode
    qpos (N, 21), qvel (N, 20)                   -> state = qpos ‖ qvel (41), as CubeTask reads it
    action (N, 5) float32                        OUTGOING already; NaN on an episode's last
                                                 row -> zero (the layout's convention)
    proprio_<key> (N, ...) x 7                   -> the 19-dim proprio in CUBE_PROPRIO_KEYS order
    pixels (N, 224, 224, 3) uint8                OGBench's front_pixels camera, purple gripper
                                                 (blosc-compressed: ``hdf5plugin``)
    reward (N,)                                  kept as incoming reward; success and the
                                                 privileged target are not stored — the env
                                                 criterion re-derives success from states

Splits: ``--val_fraction`` of the episodes (a fixed permutation under ``--split_seed``)
become ``val-expert``, the rest ``expert``, each in file order. ``--n_episodes`` converts
a leading subset. Frames are stored uncompressed (~30 MB per episode), so the full
collection is ~300 GB; run it as a job, not on a login node.

Usage (``uv sync --extra data-lewm`` for h5py + hdf5plugin)::

    python -m jepa_agent.data.envs.ogbench_cube_convert --h5 <path>/cube_single_expert.h5 \\
        --out <collections_root>/og-cube-single [--n_episodes 2000] [--val_fraction 0.1]
"""

import argparse
import logging
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.collection import CollectionWriter, Episode
from jepa_agent.envs.ogbench.state import CUBE_PROPRIO_KEYS, TASKS

log = logging.getLogger(__name__)

ENV_NAME = "ogbench_cube_single"
LOWDIM_KEYS = ("qpos", "qvel", "action", "reward")
PROPRIO_H5_KEYS = tuple(k.replace("/", "_") for k in CUBE_PROPRIO_KEYS)


def split_episodes(n_episodes: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """(train, val) episode ids: a fixed permutation, each side back in file order."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    perm = np.random.default_rng(seed).permutation(n_episodes)
    n_val = round(n_episodes * val_fraction)
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())


def _episodes(f: Any, lowdim: dict[str, np.ndarray], ids: Sequence[int]) -> Iterator[Episode]:
    offsets, lengths = f["ep_offset"][:], f["ep_len"][:]
    for e in ids:
        lo, hi = int(offsets[e]), int(offsets[e]) + int(lengths[e])
        action = lowdim["action"][lo:hi].copy()
        nan_rows = np.isnan(action).any(axis=1)
        if nan_rows.any() and not (nan_rows.sum() == 1 and nan_rows[-1]):
            raise ValueError(
                f"episode {e}: NaN actions inside the episode (rows {nan_rows.nonzero()[0]})"
            )
        action[-1] = 0.0  # outgoing: no action leaves the last frame
        yield Episode(
            states=torch.from_numpy(
                np.concatenate([lowdim["qpos"][lo:hi], lowdim["qvel"][lo:hi]], axis=1)
            ),
            actions=torch.from_numpy(action),
            rewards=torch.from_numpy(np.nan_to_num(lowdim["reward"][lo:hi])),
            frames=torch.from_numpy(np.asarray(f["pixels"][lo:hi], dtype=np.uint8)),
            proprio=torch.from_numpy(
                np.concatenate(
                    [lowdim[k][lo:hi].reshape(hi - lo, -1) for k in PROPRIO_H5_KEYS], axis=1
                )
            ),
        )


def convert(
    h5_path: Path,
    out: Path,
    n_episodes: int | None = None,
    val_fraction: float = 0.1,
    split_seed: int = 42,
    overwrite: bool = False,
) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401  (registers the blosc filter the pixels use)

    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty (pass --overwrite)")
        shutil.rmtree(out)
    with h5py.File(h5_path, "r") as f:
        total = len(f["ep_offset"])
        n = total if n_episodes is None else min(n_episodes, total)
        keys = LOWDIM_KEYS + PROPRIO_H5_KEYS
        missing = [k for k in (*keys, "pixels", "ep_len") if k not in f]
        if missing:
            raise KeyError(f"{h5_path}: missing {missing}")
        last = int(f["ep_offset"][n - 1]) + int(f["ep_len"][n - 1])
        lowdim = {k: np.asarray(f[k][:last], dtype=np.float32) for k in keys}
        train, val = split_episodes(n, val_fraction, split_seed)
        writer = CollectionWriter(TASKS[ENV_NAME], ENV_NAME, out)
        source = {"path": str(h5_path), "split_seed": split_seed, "val_fraction": val_fraction}
        writer.add_split("expert", _episodes(f, lowdim, train), {**source, "episodes": train})
        if val:
            writer.add_split("val-expert", _episodes(f, lowdim, val), {**source, "episodes": val})
    return writer.write(h5_path.stem)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--h5", type=Path, required=True, help="LeWM cube_single_expert.h5")
    p.add_argument("--out", type=Path, required=True, help="collection directory to write")
    p.add_argument("--n_episodes", type=int, default=None, help="convert only the first N episodes")
    p.add_argument("--val_fraction", type=float, default=0.1, help="held out as val-expert")
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    convert(args.h5, args.out, args.n_episodes, args.val_fraction, args.split_seed, args.overwrite)


if __name__ == "__main__":
    main()
