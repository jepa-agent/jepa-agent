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
        assert ms.eval_pick_cube(at_goal, at_goal).success
        beyond = make_state("maniskill_pickcube", obj_to_goal_pos=[0.026, 0, 0])
        assert not ms.eval_pick_cube(beyond, beyond).success

    def test_pick_cube_requires_static_arm(self):
        moving = make_state(
            "maniskill_pickcube", obj_to_goal_pos=[0.0, 0, 0], qvel=[0.3] + [0.0] * 8
        )
        assert not ms.eval_pick_cube(moving, moving).success
        # gripper-finger velocity (last 2 qvel dims) does not count
        fingers = make_state(
            "maniskill_pickcube", obj_to_goal_pos=[0.0, 0, 0], qvel=[0.0] * 7 + [0.5, 0.5]
        )
        assert ms.eval_pick_cube(fingers, fingers).success

    def test_push_cube_boundary_and_table(self):
        inside = make_state(
            "maniskill_pushcube", goal_pos=[0.09, 0, 1e-3], obj_pose=[0, 0, 0.02, 1, 0, 0, 0]
        )
        assert ms.eval_push_cube(inside, inside).success
        outside = make_state(
            "maniskill_pushcube", goal_pos=[0.11, 0, 1e-3], obj_pose=[0, 0, 0.02, 1, 0, 0, 0]
        )
        assert not ms.eval_push_cube(outside, outside).success
        lifted = make_state(
            "maniskill_pushcube", goal_pos=[0.0, 0, 1e-3], obj_pose=[0, 0, 0.1, 1, 0, 0, 0]
        )
        assert not ms.eval_push_cube(lifted, lifted).success

    def test_poke_cube_boundary(self):
        inside = make_state("maniskill_pokecube", cube_to_goal_pos=[0.04, 0, 0])
        assert ms.eval_poke_cube(inside, inside).success
        outside = make_state("maniskill_pokecube", cube_to_goal_pos=[0.06, 0, 0])
        assert not ms.eval_poke_cube(outside, outside).success
        # z distance does not count: the criterion is planar
        tall = make_state("maniskill_pokecube", cube_to_goal_pos=[0.0, 0, 0.5])
        assert ms.eval_poke_cube(tall, tall).success

    def test_state_dist_metric(self):
        a = make_state("maniskill_pushcube", obj_pose=[0, 0, 0.02, 1, 0, 0, 0])
        b = make_state("maniskill_pushcube", obj_pose=[0.3, 0.4, 0.02, 1, 0, 0, 0])
        assert ms.eval_push_cube(a, b).metrics["state_dist"] == pytest.approx(0.5)


def test_controllers_match_mmbench2():
    """mmbench2 ``MANISKILL_TASKS`` / ``tasks.json``: pick is 4d position control,
    poke and push are 7d pose control (push was misdeclared 4d once; its expert
    split drives all 7 dims)."""
    expect = {
        "maniskill_pickcube": ("pd_ee_delta_pos", 4),
        "maniskill_pokecube": ("pd_ee_delta_pose", 7),
        "maniskill_pushcube": ("pd_ee_delta_pose", 7),
    }
    assert {k: (v.control_mode, v.action_dim) for k, v in ms.TASKS.items()} == expect


def test_layout_dims():
    assert ms.TASKS["maniskill_pickcube"].state_dim == 42
    assert ms.TASKS["maniskill_pokecube"].state_dim == 54
    assert ms.TASKS["maniskill_pushcube"].state_dim == 35


@pytest.mark.parametrize("task", sorted(ms.TASKS))
def test_goal_state_from_init_is_successful(task):
    rng = np.random.default_rng(0)
    spec = ms.TASKS[task]
    init = make_state(task)
    # scatter the movable object away from its goal
    obj_key = "cube_pose" if "cube_pose" in spec.layout else "obj_pose"
    init[spec.layout[obj_key].start : spec.layout[obj_key].start + 3] = rng.normal(size=3) * 0.1
    if task == "maniskill_pickcube":
        init[spec.layout["goal_pos"]] = [0.1, 0.1, 0.2]
        obj = init[spec.layout["obj_pose"].start : spec.layout["obj_pose"].start + 3]
        init[spec.layout["obj_to_goal_pos"]] = init[spec.layout["goal_pos"]] - obj
    elif task == "maniskill_pokecube":
        init[spec.layout["cube_to_goal_pos"]] = [0.2, 0.1, 0.0]
    else:
        init[spec.layout["goal_pos"]] = [0.2, 0.1, 1e-3]
    goal = ms.goal_state_from_init(task, init)
    assert spec.eval_fn(goal, goal).success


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
        env.sample_random_init_goal_states(0)
    except Exception as exc:  # no Vulkan/GPU on this node
        pytest.skip(f"ManiSkill renderer unavailable: {exc}")
    yield env
    env.close()


@pytest.mark.env
def test_satisfies_protocol(pushcube_env):
    from jepa_agent.envs.core import AgentEnv

    assert isinstance(pushcube_env, AgentEnv)


@pytest.mark.env
def test_prepare_step_rollout_shapes(pushcube_env):
    env = pushcube_env
    init, goal = env.sample_random_init_goal_states(3)
    assert init.shape == (35,) and goal.shape == (35,)
    obs, state = env.prepare(3, init, goal=goal)
    assert obs["visual"].shape == (64, 64, 3) and obs["visual"].dtype == np.uint8
    assert obs["proprio"].shape == (1,)
    np.testing.assert_allclose(state[:18], init[:18], atol=1e-4)  # qpos/qvel restored

    actions = np.zeros((4, env.action_dim), dtype=np.float32)
    feedback = env.step(actions)
    assert feedback.obs["visual"].shape == (5, 64, 64, 3)
    assert feedback.success.shape == (4,)

    obses, states = env.rollout(3, init, actions)
    assert obses["visual"].shape == (5, 64, 64, 3)
    assert states.shape == (5, 35)


@pytest.mark.env
def test_restore_is_deterministic(pushcube_env):
    env = pushcube_env
    init, _ = env.sample_random_init_goal_states(7)
    _, s1 = env.prepare(7, init)
    _, s2 = env.prepare(7, init)
    np.testing.assert_allclose(s1, s2, atol=1e-5)
