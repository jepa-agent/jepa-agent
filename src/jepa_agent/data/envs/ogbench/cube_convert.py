"""LeWM's OGBench cube collection (``cube_single_expert.h5``): its episodes and split.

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

Splits: ``val_fraction`` of the episodes (a fixed permutation under ``seed``)
become ``val``, the rest ``train``, each in file order. The converter that reads
it is the ``ogbench-cube`` kind of :mod:`jepa_agent.data.lerobot`; this module
keeps the file's episode iterator and split (``uv sync --extra data-lewm`` for
h5py + hdf5plugin).
"""

import logging
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch

from jepa_agent.data.collection import Episode
from jepa_agent.envs.ogbench.state import CUBE_PROPRIO_KEYS

log = logging.getLogger(__name__)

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
