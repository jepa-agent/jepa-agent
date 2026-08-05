"""Global seeding.

The call ORDER of global-RNG consumers is load-bearing for reproducibility:
``seed_everything`` must run before dataset construction (slice permutation draws
from the global numpy RNG) and before goal preparation (segment sampling draws
from the global ``random`` module). Do not reorder those calls.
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
