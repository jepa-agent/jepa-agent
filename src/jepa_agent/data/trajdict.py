"""Helpers for trajectory dicts: mappings from key to a (batch, time, ...) array.

These are the torch-side counterparts of the numpy-only helpers in
``jepa_agent.envs.core`` (``aggregate_dct`` generalizes ``stack_obs_dicts`` to
tensors). Planners and evaluators move data as trajectory dicts throughout.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

TrajDict = dict[str, torch.Tensor | np.ndarray]


def move_to_device(
    dct: dict[str, torch.Tensor], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Move every tensor value to ``device``, in place, and return the dict."""
    for key, value in dct.items():
        if isinstance(value, torch.Tensor):
            dct[key] = value.to(device)
    return dct


def slice_trajdict_with_t[T: (torch.Tensor, np.ndarray)](
    data_dict: dict[str, T],
    start_idx: int = 0,
    end_idx: int | None = None,
    step: int = 1,
) -> dict[str, T]:
    """Slice every value along the time axis (dim 1)."""
    if end_idx is None:
        end_idx = max(arr.shape[1] for arr in data_dict.values())
    return {key: arr[:, start_idx:end_idx:step, ...] for key, arr in data_dict.items()}


def concat_trajdict(dcts: Sequence[Mapping[str, Any]]) -> TrajDict:
    """Concatenate trajectory dicts along the time axis (dim 1)."""
    full_dct: TrajDict = {}
    for k in dcts[0]:
        first = dcts[0][k]
        if isinstance(first, np.ndarray):
            full_dct[k] = np.concatenate([dct[k] for dct in dcts], axis=1)
        elif isinstance(first, torch.Tensor):
            full_dct[k] = torch.cat([dct[k] for dct in dcts], dim=1)
        else:
            raise TypeError(f"Unsupported data type: {type(first)}")
    return full_dct


def aggregate_dct(dcts: Sequence[Mapping[str, Any]]) -> TrajDict:
    """Stack a sequence of dicts into one dict with a new leading axis per key."""
    collected: dict[str, list[torch.Tensor | np.ndarray]] = {}
    for dct in dcts:
        for key, value in dct.items():
            collected.setdefault(key, []).append(value)
    full_dct: TrajDict = {}
    for key, values in collected.items():
        if isinstance(values[0], torch.Tensor):
            full_dct[key] = torch.stack(values)  # type: ignore[arg-type]
        else:
            full_dct[key] = np.stack(values)
    return full_dct


def sample_tensors(
    tensors: list[torch.Tensor | None],
    n: int,
    indices: Sequence[int] | torch.Tensor | None = None,
) -> list[torch.Tensor | None]:
    """Index every non-None tensor with ``indices`` (default: n random rows), in place."""
    if indices is None:
        b = tensors[0].shape[0] if tensors[0] is not None else 0
        indices = torch.randperm(b)[:n]
    index_tensor = torch.as_tensor(indices)
    for i, tensor in enumerate(tensors):
        if tensor is not None:
            tensors[i] = tensor[index_tensor]
    return tensors
