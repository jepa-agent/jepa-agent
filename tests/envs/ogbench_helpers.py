"""Gating shared by the OGBench sim-backed tests: one GL probe per session, like
``test_pointmaze.gl_available``. The probe boots the smallest maze once."""

import pytest


def gl_available() -> bool:
    try:
        import ogbench  # noqa: F401

        from jepa_agent.envs.ogbench.wrapper import OGBenchAgentEnv

        env = OGBenchAgentEnv(task="ogbench_point_maze", image_size=16)
        env.reset(0, env.sample_random_start_state(0))  # renders a frame
        env.close()
        return True
    except Exception:  # anything from a missing extra to no GL context
        return False


needs_gl = pytest.mark.skipif(
    not gl_available(), reason="ogbench extra or GL backend missing (set MUJOCO_GL=osmesa/egl)"
)
