"""Meta-World env: pure state-layer tests plus a sim-backed env-tier smoke.

The success criterion and state layout are simulator-free (numpy only), so the
success-criterion suite runs everywhere. The sim-backed test needs the
``envs-metaworld`` extra AND a GL-capable node; it skips when either is missing.
"""

import numpy as np
import pytest

from jepa_agent.envs.metaworld import state as mw


def make_state(task_key: str, *, obj=None, goal=None, success=0.0, extra=20) -> np.ndarray:
    """A state vector [obs(39) | success(1) | qpos/qvel pad(extra)] with obj/goal set."""
    vec = np.zeros(mw.OBS_DIM + 1 + extra)
    if obj is not None:
        vec[mw.OBJ] = obj
    if goal is not None:
        vec[mw.GOAL] = goal
    vec[mw.SUCCESS_IDX] = success
    return vec


class TestSuccessCriterion:
    def test_registry_covers_mt50(self):
        assert len(mw.TASKS) == 50
        assert set(mw.TASKS) == {mw.slug(t) for t in mw.MT50_TASKS}

    def test_slug(self):
        assert mw.slug("drawer-open-v3") == "metaworld_drawer_open"
        assert mw.slug("sweep-into-v3") == "metaworld_sweep_into"

    def test_drawer_open_boundary(self):
        """drawer-open native success = handle-to-target <= 0.03 (transcribed)."""
        task = mw.TASKS["metaworld_drawer_open"]
        at = make_state("metaworld_drawer_open", obj=[0.03, 0, 0], goal=[0, 0, 0])
        assert task.eval(at, at).success
        beyond = make_state("metaworld_drawer_open", obj=[0.031, 0, 0], goal=[0, 0, 0])
        assert not task.eval(beyond, beyond).success

    def test_per_task_thresholds(self):
        # button-press is tighter (0.02) than pick-place (0.07)
        bp = mw.TASKS["metaworld_button_press"]
        pp = mw.TASKS["metaworld_pick_place"]
        s = make_state("x", obj=[0.05, 0, 0], goal=[0, 0, 0])
        assert not bp.eval(s, s).success  # 0.05 > 0.02
        assert pp.eval(s, s).success  # 0.05 <= 0.07

    def test_bespoke_uses_native_flag(self):
        """assembly has no distance threshold -> eval reads the carried native flag."""
        task = mw.TASKS["metaworld_assembly"]
        assert task.success_thresh is None
        far = make_state("metaworld_assembly", obj=[1, 1, 1], goal=[0, 0, 0], success=1.0)
        assert task.eval(far, far).success  # flag set despite obj far from goal
        no_flag = make_state("metaworld_assembly", obj=[0, 0, 0], goal=[0, 0, 0], success=0.0)
        assert not task.eval(no_flag, no_flag).success

    def test_goal_from_init_is_a_success_state(self):
        """The synthesized goal must satisfy eval, for both criterion kinds."""
        for key in ("metaworld_drawer_open", "metaworld_assembly", "metaworld_sweep"):
            task = mw.TASKS[key]
            init = make_state(key, obj=[0.5, 0.3, 0.1], goal=[0.9, 0.1, 0.2], success=0.0)
            g = task.goal_from_init(init)
            assert task.eval(g, g).success
            np.testing.assert_allclose(g[mw.OBJ], g[mw.GOAL])  # object placed at the goal

    def test_state_dist_metric(self):
        task = mw.TASKS["metaworld_drawer_open"]
        a = make_state("metaworld_drawer_open", obj=[0, 0, 0])
        b = make_state("metaworld_drawer_open", obj=[0.3, 0.4, 0.0])
        assert task.eval(a, b).metrics["state_dist"] == pytest.approx(0.5)


@pytest.mark.env
def test_metaworld_sim_roundtrip():
    """Sim-backed: make_env -> reset -> step -> evaluate on the drawer task."""
    pytest.importorskip("metaworld")
    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv
    from jepa_agent.envs.registration import make_env

    env = make_env("metaworld_drawer_open", image_size=84, max_episode_steps=20)
    assert isinstance(env, MetaworldAgentEnv)  # narrow AgentEnv -> concrete (for action_dim)
    try:
        start = env.sample_random_start_state(seed=0)
        goal = env.sample_random_goal_state(seed=0, start_state=start)
        obs, state = env.reset(seed=0, state=start)
        assert obs["visual"].shape == (84, 84, 3)
        assert obs["visual"].dtype == np.uint8
        assert state.shape[0] >= mw.OBS_DIM + 1
        obses, states = env.step(np.zeros((3, env.action_dim), dtype=np.float32))
        assert obses["visual"].shape == (3, 84, 84, 3)
        assert states.shape[0] == 3
        res = env.evaluate(states[-1], goal)
        assert isinstance(res.success, bool)
        assert "obj_to_goal" in res.metrics
    finally:
        env.close()
