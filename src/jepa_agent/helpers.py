"""Process-level plumbing every layer uses: seeding and device placement.
Domain helpers live with their domain (trajectory-dict operations in
:mod:`jepa_agent.data.trajdict`, obs stacking in :mod:`jepa_agent.envs.core`).
"""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed ``random``, numpy's global RNG, and torch (all CUDA devices if present)."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- consumers draw from the legacy global RNG
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(
    dct: dict[str, torch.Tensor], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Move every tensor value to ``device``, in place, and return the dict."""
    for key, value in dct.items():
        if isinstance(value, torch.Tensor):
            dct[key] = value.to(device)
    return dct
