"""Headless physics tests with opt-in cluster rendering."""

import os

import numpy as np
import pytest

pytest.importorskip("mujoco")

from jepa_agent.envs.pointmaze.env import MAZE_SPECS, WALL, PointMazeEnv, point_maze_xml

pytestmark = pytest.mark.env


def reset(env, state):
    env.seed(0)
    env.set_init_state(np.asarray(state))
    return env.reset()


def test_ego_frames_depend_on_pose(gl_available):
    env = PointMazeEnv(view="egocentric", render_size=32)
    try:
        env.prepare_for_render()
        a, _ = reset(env, [0.8, 1.2, 0, 0, 0])
        b, _ = reset(env, [0.8, 1.2, 0, 0, np.pi / 2])
        c, _ = reset(env, [0.8, 2.6, 0, 0, 0])
        assert a["visual"].shape == (32, 32, 3)
        assert a["visual"].dtype == np.uint8
        assert not np.array_equal(a["visual"], b["visual"])
        assert not np.array_equal(a["visual"], c["visual"])
        camera = env.data.camera("egocentric")
        np.testing.assert_allclose(camera.xpos, [1.9, 3.8, 0.3])
        np.testing.assert_allclose(-camera.xmat.reshape(3, 3)[:, 2], [1, 0, 0], atol=1e-12)
    finally:
        env.close()


def test_heading_ema_rest_and_restore():
    env = PointMazeEnv(view="egocentric", action_mode="world")
    restored = PointMazeEnv(view="egocentric", action_mode="world")
    try:
        _, state = reset(env, [0.8, 0.8, 0, 0, 1.2])
        assert state.shape == (7,)
        env.step(np.zeros(2))
        assert env.heading == 1.2
        env.data.qvel[:] = [0, 2]
        env._update_heading()
        np.testing.assert_allclose(env.heading_velocity, [0, 0.4])
        assert env.heading == pytest.approx(np.pi / 2)
        for action in ([0.2, 0.3], [-0.1, 0.2]):
            _, _, _, info = env.step(np.array(action))
        assert info["heading"] == pytest.approx(info["state"][4])
        obs, state = reset(restored, info["state"])
        np.testing.assert_array_equal(obs["proprio"], state)
        for action in np.random.default_rng(4).uniform(-1, 1, (8, 2)):
            a = env.step(action)[3]["state"]
            b = restored.step(action)[3]["state"]
            np.testing.assert_allclose(a, b, atol=2e-6)
    finally:
        env.close()
        restored.close()


def test_default_topdown_pixels_and_physics_unchanged(gl_available):
    default = PointMazeEnv(render_size=32)
    explicit = PointMazeEnv(render_size=32, view="topdown", wall_style="uniform")
    ego = PointMazeEnv(
        render_size=32,
        view="egocentric",
        wall_style="dense",
        action_mode="world",
        agent_radius=0.1,
        ego_cam_back=0,
    )
    try:
        for env in (default, explicit, ego):
            env.prepare_for_render()
            reset(env, [0.8, 0.8, 0, 0])
        for action in np.random.default_rng(0).uniform(-1, 1, (20, 2)):
            a, _, _, ai = default.step(action)
            b, _, _, bi = explicit.step(action)
            _, _, _, ci = ego.step(action)
            np.testing.assert_array_equal(a["visual"], b["visual"])
            np.testing.assert_array_equal(ai["state"], bi["state"])
            np.testing.assert_array_equal(ai["state"], ci["state"][:4])
        # Independent legacy camera path: same free-camera parameters and flip.
        mujoco = default._mujoco
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(default.model, camera)
        static = [
            i
            for i in range(default.model.ngeom)
            if "particle" not in (default.model.geom(i).name or "")
        ]
        camera.lookat[:] = np.median(default.data.geom_xpos[static], axis=0)
        camera.distance = default.model.stat.extent
        camera.azimuth, camera.elevation = 90, -90
        assert default._renderer is not None
        default._renderer.update_scene(default.data, camera=camera)
        np.testing.assert_array_equal(a["visual"], default._renderer.render()[::-1])
    finally:
        for env in (default, explicit, ego):
            env.close()


def test_dense_colors_are_fixed_and_do_not_change_collision_geometry():
    envs = [PointMazeEnv(view="egocentric", wall_style="dense", wall_seed=s) for s in (7, 7, 8)]
    try:
        colors = [e.model.geom_rgba.copy() for e in envs]
        np.testing.assert_array_equal(colors[0], colors[1])
        assert not np.array_equal(colors[0], colors[2])
        wall_colors = []
        for i in range(envs[0].model.ngeom):
            geom = envs[0].model.geom(i)
            if geom.name.startswith("wall_visual_"):
                assert geom.contype[0] == geom.conaffinity[0] == 0
                assert geom.size[2] == pytest.approx(0.6)
                wall_colors.append(geom.rgba.copy())
            elif geom.name.startswith("wall_"):
                np.testing.assert_array_equal(geom.size, [0.5, 0.5, 0.2])
        assert len(np.unique(wall_colors, axis=0)) == len(wall_colors)
    finally:
        for env in envs:
            env.close()


@pytest.fixture
def gl_available():
    if os.environ.get("POINTMAZE_RENDER_SMOKE") != "1":
        pytest.skip("opt-in cluster rendering: POINTMAZE_RENDER_SMOKE=1 MUJOCO_GL=egl")
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    try:
        renderer = mujoco.Renderer(model, height=32, width=32)
    except Exception as exc:
        pytest.skip(f"GL renderer unavailable: {exc}")
    renderer.close()


@pytest.mark.parametrize("maze,count", [("u_maze", 4), ("medium", 6)])
@pytest.mark.parametrize("requested", [None, 0, 3])
def test_sparse_exact_count_adjacent_distinct_and_fixed(maze, count, requested):
    count = count if requested is None else requested
    envs = [
        PointMazeEnv(
            maze_spec=MAZE_SPECS[maze],
            view="egocentric",
            wall_style="sparse",
            n_landmarks=requested,
            wall_seed=seed,
        )
        for seed in (7, 7, 8)
    ]
    try:
        env = envs[0]
        colors = []
        for w, h in np.argwhere(env.maze_arr == WALL):
            base = env.model.geom(f"wall_{w}_{h}")
            visual = env.model.geom(f"wall_visual_{w}_{h}")
            np.testing.assert_array_equal(base.rgba, visual.rgba)
            np.testing.assert_array_equal(base.matid, visual.matid)
            if base.matid[0] == -1:
                colors.append(base.rgba.copy())
                assert any(
                    0 <= x < env.maze_arr.shape[0]
                    and 0 <= y < env.maze_arr.shape[1]
                    and env.maze_arr[x, y] != WALL
                    for x, y in ((w - 1, h), (w + 1, h), (w, h - 1), (w, h + 1))
                )
            else:
                assert base.matid[0] == env.model.material("wall").id
        assert len(colors) == count
        assert len(np.unique(colors, axis=0)) == count
        np.testing.assert_array_equal(env.model.geom_rgba, envs[1].model.geom_rgba)
        if count:
            assert not np.array_equal(env.model.geom_rgba, envs[2].model.geom_rgba)
        before = env.model.geom_rgba.copy()
        reset(env, [0.8, 0.8, 0, 0])
        env.step(np.zeros(2))
        np.testing.assert_array_equal(before, env.model.geom_rgba)
    finally:
        for env in envs:
            env.close()


def test_deprecated_alias_matches_dense():
    with pytest.warns(DeprecationWarning, match="dense"):
        alias = PointMazeEnv(view="egocentric", wall_style="landmarks", wall_seed=12)
    dense = PointMazeEnv(view="egocentric", wall_style="dense", wall_seed=12)
    try:
        assert alias.wall_style == "dense"
        np.testing.assert_array_equal(alias.model.geom_rgba, dense.model.geom_rgba)
        np.testing.assert_array_equal(alias.model.geom_matid, dense.model.geom_matid)
    finally:
        alias.close()
        dense.close()


@pytest.mark.parametrize(
    "kwargs,fovy,height", [({}, 120, 0.3), ({"ego_fovy": 105, "ego_cam_height": 0.4}, 105, 0.4)]
)
def test_camera_and_floor_settings_cpu(kwargs, fovy, height):
    env = PointMazeEnv(view="egocentric", **kwargs)
    try:
        camera = env.model.camera("egocentric")
        assert camera.fovy[0] == pytest.approx(fovy)
        np.testing.assert_array_equal(camera.pos, [0, 0, height])
        floor = env.model.material("groundplane")
        np.testing.assert_array_equal(floor.texrepeat, [1, 1])
        assert floor.texuniform[0]
    finally:
        env.close()


def test_topdown_model_unchanged_cpu():
    env = PointMazeEnv(ego_fovy=110, ego_cam_height=0.7, n_landmarks=2)
    try:
        reference = env._mujoco.MjModel.from_xml_string(point_maze_xml(env.str_maze_spec))
        assert env.model.ncam == reference.ncam == 0
        texture_data = "tex_data" if hasattr(env.model, "tex_data") else "tex_rgb"
        np.testing.assert_array_equal(
            getattr(env.model, texture_data), getattr(reference, texture_data)
        )
        for name in (
            "geom_rgba",
            "geom_matid",
            "geom_pos",
            "geom_size",
            "mat_texrepeat",
            "mat_texuniform",
            "body_mass",
            "dof_damping",
        ):
            np.testing.assert_array_equal(getattr(env.model, name), getattr(reference, name))
    finally:
        env.close()


@pytest.mark.parametrize(
    "kwargs", [{"n_landmarks": -1}, {"n_landmarks": 1000}, {"ego_fovy": 180}, {"ego_cam_height": 0}]
)
def test_invalid_appearance_settings(kwargs):
    with pytest.raises(ValueError):
        PointMazeEnv(view="egocentric", wall_style="sparse", **kwargs)


def test_nearest_wall_frame_has_detail(gl_available):
    env = PointMazeEnv(view="egocentric", render_size=64)
    try:
        env.prepare_for_render()
        # Cell (1, 1), looking toward wall (0, 1), exactly 0.5 away.
        obs, _ = reset(env, [0.8, 0.8, 0, 0, np.pi])
        assert np.unique(obs["visual"].reshape(-1, 3), axis=0).shape[0] > 8
        assert (
            np.abs(
                obs["visual"][-16:].astype(float).mean(axis=(0, 1))
                - obs["visual"][24:40].astype(float).mean(axis=(0, 1))
            ).max()
            > 5
        )
    finally:
        env.close()


@pytest.mark.parametrize("style", ["uniform", "sparse", "dense"])
def test_appearance_preserves_physics_cpu(style):
    topdown = PointMazeEnv()
    ego = PointMazeEnv(
        view="egocentric", wall_style=style, action_mode="world", agent_radius=0.1, ego_cam_back=0
    )
    try:
        for env in (topdown, ego):
            reset(env, [0.8, 0.8, 0, 0])
        for action in np.random.default_rng(0).uniform(-1, 1, (20, 2)):
            a = topdown.step(action)[3]["state"]
            b = ego.step(action)[3]["state"]
            np.testing.assert_array_equal(a, b[:4])
    finally:
        topdown.close()
        ego.close()


def test_ego_hides_target_disc_cpu():
    ego = PointMazeEnv(view="egocentric", wall_style="sparse")
    top = PointMazeEnv()
    try:
        assert ego.model.site("target_site").rgba[3] == 0.0
        assert ego.model.site("target_site").matid[0] == -1
        assert top.model.site("target_site").matid[0] != -1
    finally:
        ego.close()
        top.close()


@pytest.mark.parametrize("view", ["topdown", "egocentric"])
def test_world_matches_original_step_cpu(view):
    default = PointMazeEnv(view=view, action_mode="world")
    reference = PointMazeEnv(view=view, action_mode="world")
    try:
        for env in (default, reference):
            reset(env, [0.8, 0.8, 0.1, -0.2])
        for action in np.random.default_rng(20).uniform(-2, 2, (30, 2)):
            actual = default.step(action)[3]["state"]
            # Original world-frame integration and heading update.
            reference.clip_velocity()
            reference.do_simulation(np.clip(action, -1, 1), reference.frame_skip)
            if view == "egocentric":
                reference._update_heading()
            reference.set_marker()
            np.testing.assert_array_equal(actual, reference._get_obs()["proprio"])
            np.testing.assert_array_equal(default.data.qpos, reference.data.qpos)
            np.testing.assert_array_equal(default.data.qvel, reference.data.qvel)
    finally:
        default.close()
        reference.close()


@pytest.mark.parametrize("view", ["topdown", "egocentric"])
def test_explicit_world_pixels_unchanged(view, gl_available):
    envs = [
        PointMazeEnv(view=view, render_size=32, action_mode="world"),
        PointMazeEnv(view=view, render_size=32, action_mode="world"),
    ]
    try:
        for env in envs:
            env.prepare_for_render()
            reset(env, [0.8, 0.8, 0, 0])
        for action in np.random.default_rng(9).uniform(-1, 1, (5, 2)):
            a, b = [env.step(action)[0] for env in envs]
            np.testing.assert_array_equal(a["visual"], b["visual"])
            np.testing.assert_array_equal(a["proprio"], b["proprio"])
    finally:
        for env in envs:
            env.close()


def test_unicycle_turn_cadence_wrap_and_no_ema():
    env = PointMazeEnv(view="egocentric", action_mode="unicycle")
    try:
        reset(env, [0.8, 0.8, 0, 0, 0])
        for k in range(1, 6):
            env.step(np.array([0, 2]))  # turn clips to one
            assert env.heading == pytest.approx(k * np.pi / 10)
            np.testing.assert_allclose(env.data.qpos, [0.8, 0.8], atol=1e-12)
        assert env.heading == pytest.approx(np.pi / 2)  # one stored step
        reset(env, [0.8, 0.8, 0, 0, -np.pi])
        env.step(np.zeros(2))
        assert env.heading == pytest.approx(np.pi)
        env.step(np.array([0, 1]))
        assert env.heading == pytest.approx(-np.pi + env.max_turn)
        np.testing.assert_array_equal(env.heading_velocity, [0, 0])
    finally:
        env.close()


@pytest.mark.parametrize("heading,axis", [(0, 0), (np.pi / 2, 1)])
@pytest.mark.parametrize("thrust", [-2, -1, 1, 2])
@pytest.mark.parametrize("forward_only", [False, True])
def test_unicycle_thrust_direction_and_clipping(heading, axis, thrust, forward_only):
    env = PointMazeEnv(
        view="egocentric",
        action_mode="unicycle",
        maze_spec=MAZE_SPECS["open"],
        forward_only=forward_only,
    )
    try:
        reset(env, [1.8, 1.8, 0, 0, heading])
        env.step(np.array([thrust, 0]))
        delta = env.data.qpos - 1.8
        assert delta[axis] * thrust > 0 if thrust > 0 or not forward_only else delta[axis] == 0
        assert delta[1 - axis] == pytest.approx(0, abs=1e-12)
        np.testing.assert_allclose(
            env.data.ctrl,
            np.clip(thrust, 0 if forward_only else -1, 1)
            * np.array([np.cos(heading), np.sin(heading)]),
        )
        assert env.heading == pytest.approx(heading)
    finally:
        env.close()


@pytest.mark.parametrize("damping", [0, 0.5, 1])
@pytest.mark.parametrize("heading", [0, 0.7, np.pi / 2])
def test_unicycle_lateral_damping_cpu(damping, heading):
    env = PointMazeEnv(
        view="egocentric",
        action_mode="unicycle",
        maze_spec=MAZE_SPECS["open"],
        damping_scale=0,
        lateral_damping=damping,
    )
    try:
        forward = np.array([np.cos(heading), np.sin(heading)])
        lateral = np.array([-forward[1], forward[0]])
        reset(env, [1.8, 1.8, *(0.2 * forward + 0.4 * lateral), heading])
        for k in range(1, 4):
            env.step(np.zeros(2))
            assert env.data.qvel @ forward == pytest.approx(0.2)
            assert env.data.qvel @ lateral == pytest.approx(0.4 * (1 - damping) ** k, abs=1e-12)
    finally:
        env.close()


def test_unicycle_state_restore_and_replay_cpu():
    envs = [PointMazeEnv(view="egocentric", action_mode="unicycle") for _ in range(2)]
    try:
        env, restored = envs
        reset(env, [0.8, 0.8, 0.1, 0, 1.23456789])
        assert env.heading == 1.23456789
        state = env.step(np.array([0.3, -0.2]))[3]["state"]
        # Column 4 is authoritative even when redundant sin/cos are inconsistent.
        inconsistent = state.copy()
        inconsistent[5:] = [99, -99]
        restored.set_state(inconsistent)
        assert restored.heading == float(state[4])
        np.testing.assert_array_equal(restored._get_obs()["proprio"], state)
        restored.reset_to_state = inconsistent
        obs, roundtrip = restored.reset()
        assert restored.heading == float(state[4])
        np.testing.assert_array_equal(obs["proprio"], roundtrip)
        np.testing.assert_array_equal(roundtrip, state)
        for action in np.random.default_rng(5).uniform(-1, 1, (8, 2)):
            a, b = [e.step(action)[3]["state"] for e in envs]
            np.testing.assert_allclose(a, b, atol=2e-6)
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action_mode": "invalid"},
        {"action_mode": "unicycle", "view": "topdown"},
        {"max_turn": -1},
        {"max_turn": np.nan},
        {"max_turn": np.inf},
        {"lateral_damping": -0.1},
        {"lateral_damping": 1.1},
        {"lateral_damping": np.nan},
    ],
)
def test_invalid_action_settings(kwargs):
    with pytest.raises(ValueError):
        PointMazeEnv(**kwargs)


def test_unicycle_camera_uses_controlled_heading(gl_available):
    env = PointMazeEnv(view="egocentric", action_mode="unicycle", render_size=32)
    try:
        env.prepare_for_render()
        before, _ = reset(env, [0.8, 0.8, 0, 0, 0])
        after = env.step(np.array([0, 1]))[0]
        assert not np.array_equal(before["visual"], after["visual"])
        np.testing.assert_allclose(
            -env.data.camera("egocentric").xmat.reshape(3, 3)[:, 2],
            [np.cos(env.heading), np.sin(env.heading), 0],
            atol=1e-12,
        )
    finally:
        env.close()


def test_unicycle_turn_precedes_lateral_projection():
    env = PointMazeEnv(
        view="egocentric",
        action_mode="unicycle",
        maze_spec=MAZE_SPECS["open"],
        max_turn=np.pi / 2,
        lateral_damping=0.75,
        damping_scale=0,
    )
    try:
        reset(env, [1.8, 1.8, 0.4, 0.2, 0])
        env.step(np.array([0, 1]))
        assert env.heading == pytest.approx(np.pi / 2)
        np.testing.assert_allclose(env.data.qvel, [0.1, 0.2], atol=1e-12)
    finally:
        env.close()


@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
def test_r25_collision_and_camera_heading(action_mode, gl_available):
    env = PointMazeEnv(
        view="egocentric",
        action_mode=action_mode,
        agent_radius=0.25,
        ego_cam_back=0.2,
        render_size=32,
    )
    try:
        assert env.model.geom("particle_geom").size[0] == 0.25
        assert env.model.body("particle").mass[0] == pytest.approx(4 * np.pi / 3)
        env.prepare_for_render()
        for heading in (0, np.pi / 2, np.pi, -0.7):
            reset(env, [0.8, 2.8, 0, 0, heading])
            for action in (np.array([0.1, 0.2]), np.zeros(2)):
                env.step(action)
                center = env.data.body("particle").xpos[:2]
                expected = center - 0.2 * np.array([np.cos(env.heading), np.sin(env.heading)])
                np.testing.assert_allclose(env.data.camera("egocentric").xpos[:2], expected)
    finally:
        env.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"view": "topdown", "agent_radius": 0.25},
        {"view": "egocentric", "agent_radius": 0.25, "ego_cam_back": 0.25},
        {"view": "egocentric", "ego_cam_back": -0.01},
        {"view": "egocentric", "ego_cam_back": np.nan},
        {"view": "egocentric", "agent_radius": 0},
        {"view": "egocentric", "agent_radius": np.inf},
    ],
)
def test_radius_validation(kwargs):
    with pytest.raises(ValueError):
        PointMazeEnv(**kwargs)


@pytest.mark.parametrize("maze", ["u_maze", "medium", "u_maze_eval"])
@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
def test_r25_sampled_positions_clear_walls(maze, action_mode):
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    wrapper = PointMazeAgentEnv(
        maze=maze,
        view="egocentric",
        action_mode=action_mode,
        agent_radius=0.25,
        ego_cam_back=0.2,
    )
    env = wrapper.env
    try:
        centers = np.argwhere(env.maze_arr == WALL) - 0.2
        for seed in range(100):
            start = wrapper.sample_random_start_state(seed)
            goal = wrapper.sample_random_goal_state(seed, start)
            env.seed(seed)
            _, state = env.reset()
            env.set_target()
            for xy in (start[:2], goal[:2], state[:2], env.get_target()):
                distances = np.linalg.norm(np.maximum(np.abs(xy - centers) - 0.5, 0), axis=1)
                assert distances.min() >= 0.26 - 1e-6
    finally:
        wrapper.close()


@pytest.mark.parametrize(
    "view,action_mode",
    [
        ("topdown", "world"),
    ],
)
def test_explicit_legacy_radius_rng_model_and_physics(view, action_mode):
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    a = PointMazeAgentEnv(view=view, action_mode=action_mode)
    b = PointMazeAgentEnv(view=view, action_mode=action_mode, agent_radius=0.1, ego_cam_back=0)
    try:
        for name in ("geom_size", "body_mass", "body_inertia", "geom_pos"):
            np.testing.assert_array_equal(getattr(a.env.model, name), getattr(b.env.model, name))
        for seed in range(10):
            sa, sb = a.sample_random_start_state(seed), b.sample_random_start_state(seed)
            np.testing.assert_array_equal(sa, sb)
            np.testing.assert_array_equal(
                a.sample_random_goal_state(seed, sa), b.sample_random_goal_state(seed, sb)
            )
            for env in (a.env, b.env):
                env.seed(seed)
            np.testing.assert_array_equal(a.env.reset()[1], b.env.reset()[1])
            for action in np.random.default_rng(seed).uniform(-1, 1, (10, 2)):
                np.testing.assert_array_equal(
                    a.env.step(action)[3]["state"], b.env.step(action)[3]["state"]
                )
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("radius", [0.5, 1.0, 2.0])
def test_random_ego_goals_never_start_solved(radius):
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    env = PointMazeAgentEnv(view="egocentric", maze_scale=2, success_radius=radius)
    try:
        redrawn = False
        for seed in range(100):
            start = env.sample_random_start_state(seed)
            rs = np.random.RandomState(seed)
            env._ego_state(rs)
            first_goal = env._ego_state(rs)
            goal = env.sample_random_goal_state(seed, start)
            assert np.linalg.norm(goal[:2] - start[:2]) > radius
            np.testing.assert_array_equal(goal, env.sample_random_goal_state(seed, start))
            redrawn |= not np.array_equal(goal, first_goal)
        assert redrawn
    finally:
        env.close()


def test_random_ego_goal_rejects_impossible_radius():
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv

    env = PointMazeAgentEnv(view="egocentric", success_radius=100)
    try:
        with pytest.raises(ValueError, match="outside the success radius"):
            env.sample_random_goal_state(0, env.sample_random_start_state(0))
    finally:
        env.close()
