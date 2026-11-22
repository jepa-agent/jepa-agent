"""Shared fixtures and path setup for the env suites."""

import sys
from pathlib import Path

import pytest

# Make ogbench_helpers importable by name from the OGBench test modules.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def rope_sim():
    """Skip only for a missing simulator or a missing GPU — nothing else.

    Deliberately narrow. A blanket ``except Exception: pytest.skip`` around the
    scene construction turns every API break, asset failure or physics
    regression into a skip, so a broken Newton reports green on a GPU node.
    """
    wp = pytest.importorskip("warp")
    pytest.importorskip("newton")
    pytest.importorskip("isaaclab")
    if wp.get_cuda_device_count() == 0:
        pytest.skip("Newton rope sim needs a CUDA device")
