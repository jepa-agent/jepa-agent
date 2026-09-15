"""Shared guards for the sim-backed env suites."""

import pytest


@pytest.fixture(scope="session")
def rope_sim():
    """Skip only for a missing simulator or a missing GPU — nothing else.

    Deliberately narrow. A blanket ``except Exception: pytest.skip`` around the
    scene construction turns every API break, asset failure or physics
    regression into a skip, so a broken Newton reports green on a GPU node.
    """
    wp = pytest.importorskip("warp")
    pytest.importorskip("newton")
    if wp.get_cuda_device_count() == 0:
        pytest.skip("Newton rope sim needs a CUDA device")
