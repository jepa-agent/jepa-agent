"""Meta-World env: pure state-layer tests plus sim-backed acceptance tests.

The success criterion and state layout are simulator-free (numpy only), so the
success-criterion suite runs everywhere. The sim-backed tests need the
``envs-metaworld`` extra AND a GL-capable node; they skip when either is missing.
The two acceptance tests mirror the collection tests asked for in review:

* ``test_metaworld_restore_replay_tracks`` — restore an expert episode's first state,
  replay its recorded actions, and assert the states and frames track the recording
  (i.e. ``restore`` reproduces the scene, not just the arm/object pose).
* ``test_metaworld_verdict_matches_native`` — for every MT50 task, at every step of a
  scripted rollout, our verdict equals Meta-World's ``info["success"]``, live and after
  a restore.
"""

import functools
import importlib.util
import os

import numpy as np
import pytest

from jepa_agent.envs.metaworld import state as mw


@functools.cache
def _sim_unavailable() -> str | None:
    """Why the sim-backed tests cannot run here, or None. Needs the extra and a
    working renderer for the backend the wrapper selects (``MUJOCO_GL``, default egl)."""
    if importlib.util.find_spec("metaworld") is None:
        return "metaworld (envs-metaworld extra) not installed"
    # MuJoCo picks its GL backend on import, so set the wrapper's default first.
    backend = os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        import metaworld  # noqa: F401
        import mujoco

        # Render one frame: GLFW without a display creates no window and does not
        # raise until something draws. Only MuJoCo code runs, so wrapper bugs still fail.
        model = mujoco.MjModel.from_xml_string("<mujoco/>")
        renderer = mujoco.Renderer(model, 16, 16)
        try:
            renderer.update_scene(mujoco.MjData(model))
            renderer.render()
        finally:
            renderer.close()
    except Exception as err:  # ImportError/OSError/FatalError, by backend and platform
        if os.environ.get("CI"):  # CI installs a renderer; a GL failure there is a failure
            raise
        return f"no GL rendering for MUJOCO_GL={backend}: {err!r}"
    return None


def require_sim() -> None:
    reason = _sim_unavailable()
    if reason:
        pytest.skip(reason)


def make_state(task_key: str, *, obj=None, goal=None, success=0.0, extra=20) -> np.ndarray:
    """A state vector [obs(39) | success(1) | mocap/qpos/qvel/rand_vec pad] with obj/goal set."""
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

    def test_verdict_is_the_native_flag(self):
        """The verdict is Meta-World's own carried ``info["success"]`` flag, for every task
        — not an object-to-goal distance (which mis-measures ~15 tasks)."""
        for key in ("metaworld_drawer_open", "metaworld_assembly", "metaworld_reach"):
            task = mw.TASKS[key]
            # flag set, object nowhere near the goal -> still a success (it is the task's own call)
            hit = make_state(key, obj=[1.0, 1.0, 1.0], goal=[0.0, 0.0, 0.0], success=1.0)
            assert task.eval(hit, hit).success
            # flag clear, object exactly at the goal -> not a success
            miss = make_state(key, obj=[0.0, 0.0, 0.0], goal=[0.0, 0.0, 0.0], success=0.0)
            assert not task.eval(miss, miss).success

    def test_success_reads_current_not_goal(self):
        """eval judges the *current* state's flag; the goal supplies only the metric target."""
        task = mw.TASKS["metaworld_drawer_open"]
        cur = make_state("x", obj=[0.2, 0, 0], goal=[0, 0, 0], success=1.0)
        goal = make_state("x", obj=[0, 0, 0], goal=[0, 0, 0], success=0.0)
        assert task.eval(goal, cur).success  # cur's flag wins, goal's flag is irrelevant

    def test_no_goal_synthesis(self):
        """Goals come from dataset segments (task_source=dset / dset_final), not synthesized,
        so the task exposes no goal_from_init (a synthetic goal's qpos would keep the object's
        start pose and mis-render the goal image). sample_random_goal_state is left to the base
        AgentEnv default, which raises (asserted sim-side in test_metaworld_sim_roundtrip)."""
        assert not hasattr(mw.TASKS["metaworld_drawer_open"], "goal_from_init")

    def test_metrics(self):
        task = mw.TASKS["metaworld_drawer_open"]
        a = make_state("metaworld_drawer_open", obj=[0, 0, 0], goal=[0, 0, 0])
        b = make_state("metaworld_drawer_open", obj=[0.3, 0.4, 0.0], goal=[0, 0, 0])
        m = task.eval(a, b).metrics  # metrics read off `b` (obj_to_goal) and `a` vs `b` head
        assert m["state_dist"] == pytest.approx(0.5)
        assert m["obj_to_goal"] == pytest.approx(0.5)


# -- sim-backed acceptance tests -------------------------------------------------------


@pytest.mark.env
def test_metaworld_sim_roundtrip():
    """Sim-backed: make_env -> reset -> step -> evaluate on the drawer task."""
    require_sim()
    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv
    from jepa_agent.envs.registration import make_env

    env = make_env("metaworld_drawer_open", image_size=84, max_episode_steps=20)
    assert isinstance(env, MetaworldAgentEnv)  # narrow AgentEnv -> concrete (for action_dim)
    try:
        start = env.sample_random_start_state(seed=0)
        # goals come from dataset segments, not synthesized -> sample_random_goal_state raises
        with pytest.raises(NotImplementedError):
            env.sample_random_goal_state(seed=0, start_state=start)
        obs, state = env.reset(seed=0, state=start)
        assert obs["visual"].shape == (84, 84, 3)
        assert obs["visual"].dtype == np.uint8
        assert state.shape[0] >= mw.STATE_HEAD
        obses, states = env.step(np.zeros((3, env.action_dim), dtype=np.float32))
        assert obses["visual"].shape == (3, 84, 84, 3)
        assert states.shape[0] == 3
        # evaluate reads the verdict off the current state; the goal is a real (stepped)
        # state — Meta-World goals come from dataset segments, never a synthesized one
        res = env.evaluate(states[-1], states[0])
        assert isinstance(res.success, bool)
        assert "obj_to_goal" in res.metrics
    finally:
        env.close()


@pytest.mark.env
def test_metaworld_restore_replay_tracks(tmp_path):
    """Restore an expert episode's first state, replay its recorded actions, and assert the
    recorded states and frames track — the reviewer's acceptance test for ``restore``."""
    require_sim()
    from jepa_agent.data.envs.metaworld_collect import collect
    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv

    task = "drawer-open-v3"
    from jepa_agent.data.lerobot import LeRobotV3Reader

    collect(task, str(tmp_path / "mw"), n_episodes=2, image_size=84, max_steps=60, seed=0)
    reader = LeRobotV3Reader(tmp_path / "mw" / "train")
    states = reader.column("observation.state").numpy()[0]  # (Tmax, S)
    actions = reader.column("action").numpy()[0]  # (Tmax, 4), outgoing
    seqlen = reader.valid_counts[0]
    rec_frames = reader.frames(0, list(range(seqlen))).numpy()  # (seqlen, H, W, 3)

    env = MetaworldAgentEnv(task=mw.slug(task), image_size=84, max_episode_steps=200)
    try:
        _, s0 = env.reset(seed=0, state=states[0])
        # the restored first state must match the recorded first state on the obs head
        np.testing.assert_allclose(s0[: mw.OBS_DIM], states[0, : mw.OBS_DIM], atol=5e-3)
        # replay the recorded outgoing actions (frames 0..seqlen-2 drive the transitions)
        replay = actions[: seqlen - 1]
        obses, sts = env.step(replay)
        # states track on the obs head (positions in metres; small integrator drift allowed)
        np.testing.assert_allclose(sts[:, : mw.OBS_DIM], states[1:seqlen, : mw.OBS_DIM], atol=2e-2)
        # frames track (mean absolute pixel error small vs the recording)
        assert obses["visual"].shape == rec_frames[1:seqlen].shape
        pix_err = np.abs(obses["visual"].astype(np.int32) - rec_frames[1:seqlen].astype(np.int32))
        assert pix_err.mean() < 2.0
    finally:
        env.close()


@pytest.mark.env
@pytest.mark.parametrize("task", mw.MT50_TASKS)
def test_metaworld_verdict_matches_native(task):
    """For every MT50 task, our verdict equals Meta-World's ``info["success"]`` at every step
    of a scripted rollout — live, and preserved after a restore. Drives the raw sim (no
    rendering) so all 50 tasks stay tractable."""
    require_sim()
    from metaworld.policies import ENV_POLICY_MAP

    from jepa_agent.envs.metaworld.wrapper import MetaworldAgentEnv

    if task not in ENV_POLICY_MAP:
        pytest.skip(f"no scripted oracle for {task}")

    env = MetaworldAgentEnv(task=mw.slug(task), image_size=84, max_episode_steps=200)
    try:
        sim = env.env
        sim.set_task(env._tasks[0])
        sim.reset()
        mwt = env._task
        policy = ENV_POLICY_MAP[task]()  # type: ignore[abstract]
        mw_obs = env._mw_obs()
        last_state = mwt.build_state(sim, mw_obs, mwt.native_success(sim, mw_obs))
        for _ in range(40):
            a = np.clip(np.asarray(policy.get_action(mw_obs), dtype=np.float32), -1.0, 1.0)
            out = sim.step(a)
            mw_obs = np.asarray(out[0], dtype=np.float64)
            info = out[4] if len(out) == 5 else out[3]
            st = mwt.build_state(sim, mw_obs, mwt.native_success(sim, mw_obs))
            assert mwt.eval(st, st).success == bool(info["success"]), (task, "live")
            last_state = st
            if info["success"]:
                break
        # restore the last state into a fresh reset and confirm the verdict is preserved
        _, restored = env.reset(seed=0, state=last_state)
        assert mwt.eval(restored, restored).success == bool(last_state[mw.SUCCESS_IDX] > 0.5), (
            task,
            "after restore",
        )
    finally:
        env.close()
