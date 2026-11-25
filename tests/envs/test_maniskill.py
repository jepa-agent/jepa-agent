"""ManiSkill env: pure state-layer tests plus sim-backed env-tier checks.

The state layouts and success criteria are simulator-free (numpy only), so the
success-criterion suite runs everywhere. Sim-backed tests need the
``envs-maniskill`` extra AND a Vulkan-capable node; they skip when either is
missing.
"""

import numpy as np
import pytest

from jepa_agent.envs.maniskill import state as ms


def make_state(task_key, **overrides):
    spec = ms.TASKS[task_key]
    vec = np.zeros(spec.state_dim)
    # unit quaternions in every pose block
    for s in spec.layout.values():
        if s.stop - s.start == 7:
            vec[s.start + 3] = 1.0
    for key, value in overrides.items():
        s = spec.layout[key]
        vec[s.start : s.start + np.size(value)] = value
    return vec


class TestSuccessCriterion:
    def test_pick_cube_boundary(self):
        at_goal = make_state("maniskill_pickcube", obj_to_goal_pos=[0.02, 0, 0])
        assert ms.TASKS["maniskill_pickcube"].eval(at_goal, at_goal).success
        beyond = make_state("maniskill_pickcube", obj_to_goal_pos=[0.026, 0, 0])
        assert not ms.TASKS["maniskill_pickcube"].eval(beyond, beyond).success

    def test_pick_cube_requires_static_arm(self):
        moving = make_state(
            "maniskill_pickcube", obj_to_goal_pos=[0.0, 0, 0], qvel=[0.3] + [0.0] * 8
        )
        assert not ms.TASKS["maniskill_pickcube"].eval(moving, moving).success
        # gripper-finger velocity (last 2 qvel dims) does not count
        fingers = make_state(
            "maniskill_pickcube", obj_to_goal_pos=[0.0, 0, 0], qvel=[0.0] * 7 + [0.5, 0.5]
        )
        assert ms.TASKS["maniskill_pickcube"].eval(fingers, fingers).success

    def test_push_cube_boundary_and_table(self):
        inside = make_state(
            "maniskill_pushcube", goal_pos=[0.09, 0, 1e-3], obj_pose=[0, 0, 0.02, 1, 0, 0, 0]
        )
        assert ms.TASKS["maniskill_pushcube"].eval(inside, inside).success
        outside = make_state(
            "maniskill_pushcube", goal_pos=[0.11, 0, 1e-3], obj_pose=[0, 0, 0.02, 1, 0, 0, 0]
        )
        assert not ms.TASKS["maniskill_pushcube"].eval(outside, outside).success
        lifted = make_state(
            "maniskill_pushcube", goal_pos=[0.0, 0, 1e-3], obj_pose=[0, 0, 0.1, 1, 0, 0, 0]
        )
        assert not ms.TASKS["maniskill_pushcube"].eval(lifted, lifted).success

    def test_poke_cube_boundary(self):
        inside = make_state("maniskill_pokecube", cube_to_goal_pos=[0.04, 0, 0])
        assert ms.TASKS["maniskill_pokecube"].eval(inside, inside).success
        outside = make_state("maniskill_pokecube", cube_to_goal_pos=[0.06, 0, 0])
        assert not ms.TASKS["maniskill_pokecube"].eval(outside, outside).success
        # z distance does not count: the criterion is planar
        tall = make_state("maniskill_pokecube", cube_to_goal_pos=[0.0, 0, 0.5])
        assert ms.TASKS["maniskill_pokecube"].eval(tall, tall).success

    def test_state_dist_metric(self):
        a = make_state("maniskill_pushcube", obj_pose=[0, 0, 0.02, 1, 0, 0, 0])
        b = make_state("maniskill_pushcube", obj_pose=[0.3, 0.4, 0.02, 1, 0, 0, 0])
        assert ms.TASKS["maniskill_pushcube"].eval(a, b).metrics["state_dist"] == pytest.approx(0.5)


class TestSuccessCriterionNewTasks:
    def test_pick_banana_boundary_and_static(self):
        ok = make_state("maniskill_pickbanana", obj_to_goal_pos=[0.02, 0, 0])
        assert ms.TASKS["maniskill_pickbanana"].eval(ok, ok).success
        far = make_state("maniskill_pickbanana", obj_to_goal_pos=[0.03, 0, 0])
        assert not ms.TASKS["maniskill_pickbanana"].eval(far, far).success
        moving = make_state("maniskill_pickbanana", obj_to_goal_pos=[0, 0, 0], qvel=[0.3] + [0] * 8)
        assert not ms.TASKS["maniskill_pickbanana"].eval(moving, moving).success

    def test_pull_cube_radius_ignores_height(self):
        inside = make_state(
            "maniskill_pullcube", goal_pos=[0.09, 0, 1e-3], obj_pose=[0, 0, 0.1, 1, 0, 0, 0]
        )
        # no on-table check upstream
        assert ms.TASKS["maniskill_pullcube"].eval(inside, inside).success
        outside = make_state(
            "maniskill_pullcube", goal_pos=[0.11, 0, 1e-3], obj_pose=[0, 0, 0.02, 1, 0, 0, 0]
        )
        assert not ms.TASKS["maniskill_pullcube"].eval(outside, outside).success

    def test_pull_cube_tool_measures_from_base(self):
        base_x = ms.PANDA_BASE_XY[0]
        near = make_state("maniskill_pullcubetool", cube_pose=[base_x + 0.59, 0, 0.025, 1, 0, 0, 0])
        assert ms.TASKS["maniskill_pullcubetool"].eval(near, near).success
        far = make_state("maniskill_pullcubetool", cube_pose=[base_x + 0.61, 0, 0.025, 1, 0, 0, 0])
        assert not ms.TASKS["maniskill_pullcubetool"].eval(far, far).success

    def test_reach_boundary(self):
        at = make_state("maniskill_reach", tcp_to_goal_pos=[0.02, 0, 0])
        assert ms.TASKS["maniskill_reach"].eval(at, at).success
        off = make_state("maniskill_reach", tcp_to_goal_pos=[0.03, 0, 0])
        assert not ms.TASKS["maniskill_reach"].eval(off, off).success

    def test_stack_cube_geometry(self):
        on = make_state(
            "maniskill_stackcube",
            cubeA_pose=[0.03, 0, 0.06, 1, 0, 0, 0],
            cubeB_pose=[0.0, 0, 0.02, 1, 0, 0, 0],
        )
        # xy offset 0.03 <= 0.0283 + 0.005
        assert ms.TASKS["maniskill_stackcube"].eval(on, on).success
        slid = make_state(
            "maniskill_stackcube",
            cubeA_pose=[0.04, 0, 0.06, 1, 0, 0, 0],
            cubeB_pose=[0.0, 0, 0.02, 1, 0, 0, 0],
        )
        assert not ms.TASKS["maniskill_stackcube"].eval(slid, slid).success
        floating = make_state(
            "maniskill_stackcube",
            cubeA_pose=[0.0, 0, 0.07, 1, 0, 0, 0],
            cubeB_pose=[0.0, 0, 0.02, 1, 0, 0, 0],
        )
        assert not ms.TASKS["maniskill_stackcube"].eval(floating, floating).success
        held = make_state(
            "maniskill_stackcube",
            cubeA_pose=[0.0, 0, 0.06, 1, 0, 0, 0],
            cubeB_pose=[0.0, 0, 0.02, 1, 0, 0, 0],
            qvel=[0.3] + [0] * 8,
        )
        assert not ms.TASKS["maniskill_stackcube"].eval(held, held).success  # arm-static proxy


def test_every_task_is_a_registered_env():
    from jepa_agent.envs import registration

    for name in ms.TASKS:
        assert name in registration._FACTORIES


def test_controllers_match_mmbench2():
    """mmbench2 ``MANISKILL_TASKS`` / ``tasks.json``: pick is 4d position control,
    poke and push are 7d pose control (push was misdeclared 4d once; its expert
    split drives all 7 dims)."""
    expect = {
        "maniskill_pickcube": ("pd_ee_delta_pos", 4),
        # not an mmbench2 task: PickCube under the other cube tasks' 7-D pose control
        "maniskill_pickcube_pose": ("pd_ee_delta_pose", 7),
        "maniskill_pokecube": ("pd_ee_delta_pose", 7),
        "maniskill_pushcube": ("pd_ee_delta_pose", 7),
        "maniskill_pickbanana": ("pd_ee_delta_pose", 7),
        "maniskill_pullcube": ("pd_ee_delta_pose", 7),
        "maniskill_pullcubetool": ("pd_ee_delta_pose", 7),
        "maniskill_reach": ("pd_ee_delta_pos", 4),
        "maniskill_stackcube": ("pd_ee_delta_pose", 7),
    }
    assert {k: (v.control_mode, v.action_dim) for k, v in ms.TASKS.items()} == expect


def test_layout_dims():
    """Last live column of each mmbench2 collection's 128-dim state."""
    dims = {
        "maniskill_pickcube": 42,
        "maniskill_pickcube_pose": 42,
        "maniskill_pokecube": 54,
        "maniskill_pushcube": 35,
        "maniskill_pickbanana": 45,
        "maniskill_pullcube": 35,
        "maniskill_pullcubetool": 39,
        "maniskill_reach": 31,
        "maniskill_stackcube": 48,
    }
    assert {k: v.state_dim for k, v in ms.TASKS.items()} == dims


@pytest.mark.parametrize("task", sorted(ms.TASKS))
def test_goal_state_from_init_is_successful(task):
    rng = np.random.default_rng(0)
    spec = ms.TASKS[task]
    lay = spec.layout
    init = make_state(task)
    # scatter the movable object (if any) away from its goal
    obj_key = next((k for k in ("cube_pose", "cubeA_pose", "obj_pose") if k in lay), None)
    if obj_key is not None:
        init[lay[obj_key].start : lay[obj_key].start + 3] = rng.normal(size=3) * 0.1
    if task in ("maniskill_pickcube", "maniskill_pickcube_pose", "maniskill_pickbanana"):
        init[lay["goal_pos"]] = [0.1, 0.1, 0.2]
        obj = init[lay["obj_pose"].start : lay["obj_pose"].start + 3]
        init[lay["obj_to_goal_pos"]] = init[lay["goal_pos"]] - obj
    elif task == "maniskill_pokecube":
        init[lay["cube_to_goal_pos"]] = [0.2, 0.1, 0.0]
    elif task == "maniskill_pullcubetool":
        init[lay["cube_pose"].start : lay["cube_pose"].start + 3] = [0.3, -0.1, 0.025]  # far
    elif task == "maniskill_stackcube":
        init[lay["cubeB_pose"].start : lay["cubeB_pose"].start + 3] = [0.05, -0.1, 0.02]
    elif task == "maniskill_reach":
        init[lay["goal_pos"]] = [0.1, 0.1, 0.2]
        init[lay["tcp_to_goal_pos"]] = [0.1, 0.1, 0.2]  # tcp at the origin
    else:  # push / pull cube: goal region on the table
        init[lay["goal_pos"]] = [0.2, 0.1, 1e-3]
    assert not spec.eval(init, init).success  # the scattered init is not a success
    goal = spec.goal_from_init(init)
    assert spec.eval(goal, goal).success


# ---------------------------------------------------------------------------
# Sim-backed tests: env tier, need mani_skill + a Vulkan-capable node.
# ---------------------------------------------------------------------------

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def pushcube_env():
    # exc_type=ImportError: mani_skill's import chain can fail on missing system
    # GL libraries, which raises a bare ImportError rather than ModuleNotFoundError.
    pytest.importorskip("mani_skill", exc_type=ImportError)
    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    env = ManiSkillAgentEnv(task="maniskill_pushcube", image_size=64)
    try:
        env.sample_random_start_state(0)
    except Exception as exc:  # no Vulkan/GPU on this node
        pytest.skip(f"ManiSkill renderer unavailable: {exc}")
    yield env
    env.close()


@pytest.mark.env
def test_satisfies_protocol(pushcube_env):
    from jepa_agent.envs.core import AgentEnv

    assert isinstance(pushcube_env, AgentEnv)


@pytest.mark.env
def test_prepare_step_shapes(pushcube_env):
    env = pushcube_env
    init = env.sample_random_start_state(3)
    goal = env.sample_random_goal_state(3, init)
    assert init.shape == (35,) and goal.shape == (35,)
    obs, state = env.reset(3, init)
    assert obs["visual"].shape == (64, 64, 3) and obs["visual"].dtype == np.uint8
    assert obs["proprio"].shape == (1,)
    np.testing.assert_allclose(state[:18], init[:18], atol=1e-4)  # qpos/qvel restored

    actions = np.zeros((4, env.action_dim), dtype=np.float32)
    obses, states = env.step(actions)
    assert obses["visual"].shape == (4, 64, 64, 3)
    assert states.shape == (4, 35)
    assert isinstance(env.evaluate(states[-1], goal).success, bool)


@pytest.mark.env
def test_restore_is_deterministic(pushcube_env):
    env = pushcube_env
    init = env.sample_random_start_state(7)
    _, s1 = env.reset(7, init)
    _, s2 = env.reset(7, init)
    np.testing.assert_allclose(s1, s2, atol=1e-5)


def test_views_and_hide_goal_are_checked_at_construction():
    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    assert ms.TASKS["maniskill_pushcube"].goal_markers == ("goal_region",)
    assert ms.TASKS["maniskill_pickcube"].goal_markers == ("goal_site",)
    with pytest.raises(ValueError, match="no goal markers"):
        ManiSkillAgentEnv(task="maniskill_stackcube", hide_goal=True)
    with pytest.raises(ValueError, match="views must name"):
        ManiSkillAgentEnv(task="maniskill_pushcube", views=("side", "top"))
    with pytest.raises(ValueError, match="distinct"):
        ManiSkillAgentEnv(task="maniskill_pushcube", views=("wrist", "wrist"))


@pytest.mark.env
def test_views_stack_side_then_wrist(pushcube_env):
    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    init = pushcube_env.sample_random_start_state(5)
    side_obs, _ = pushcube_env.reset(5, init)
    env = ManiSkillAgentEnv(task="maniskill_pushcube", image_size=64, views=("side", "wrist"))
    try:
        obs, _ = env.reset(5, init)
        assert obs["visual"].shape == (64, 64, 6) and obs["visual"].dtype == np.uint8
        np.testing.assert_array_equal(obs["visual"][..., :3], side_obs["visual"].reshape(64, 64, 3))
        assert np.abs(obs["visual"][..., 3:].astype(int) - obs["visual"][..., :3]).mean() > 10
        obses, _ = env.step(np.zeros((2, env.action_dim), dtype=np.float32))
        assert obses["visual"].shape == (2, 64, 64, 6)
    finally:
        env.close()


@pytest.mark.env
def test_hide_goal_changes_pixels_only(pushcube_env):
    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    init = pushcube_env.sample_random_start_state(5)
    goal = pushcube_env.sample_random_goal_state(5, init)
    shown, shown_state = pushcube_env.reset(5, init)
    env = ManiSkillAgentEnv(task="maniskill_pushcube", image_size=64, hide_goal=True)
    try:
        hidden, hidden_state = env.reset(5, init)
        np.testing.assert_allclose(hidden_state, shown_state, atol=1e-6)
        assert np.abs(hidden["visual"].astype(int) - shown["visual"]).sum() > 0
        assert env.evaluate(goal, goal).success
    finally:
        env.close()


@pytest.mark.env
def test_a_scene_rebuilt_on_reset_keeps_its_hidden_goal_and_wrist_camera(pushcube_env):
    """PickSingleYCB rebuilds its scene on every reset: the goal marker stays hidden and the
    wrist camera captures the new scene, not the one it was first mounted in. (The
    PushCube fixture skips this where the renderer is unavailable.)"""
    from mani_skill import ASSET_DIR

    from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

    if not (ASSET_DIR / "assets" / "mani_skill2_ycb").is_dir():
        pytest.skip("YCB assets missing: python -m mani_skill.utils.download_asset ycb")
    task, views = "maniskill_pickbanana", ("side", "wrist")
    env = ManiSkillAgentEnv(task=task, image_size=64, hide_goal=True, views=views)
    shown = ManiSkillAgentEnv(task=task, image_size=64, views=views)
    try:
        env.reset(1, env.sample_random_start_state(1))
        first = env.env.unwrapped.scene
        init = env.sample_random_start_state(2)
        hidden, _ = env.reset(2, init)
        assert env.env.unwrapped.scene is not first  # the task did rebuild it
        visible, _ = shown.reset(2, init)
        assert np.abs(hidden["visual"][..., :3].astype(int) - visible["visual"][..., :3]).sum() > 0
        fresh = ManiSkillAgentEnv(task=task, image_size=64, hide_goal=True, views=views)
        try:
            again, _ = fresh.reset(2, init)
            np.testing.assert_array_equal(hidden["visual"], again["visual"])
        finally:
            fresh.close()
    finally:
        env.close()
        shown.close()
