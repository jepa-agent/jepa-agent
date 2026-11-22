"""Tiny on-cluster round trip through the production collector and reader."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("mujoco")

from jepa_agent.data.envs.point_maze_ego import load_point_maze_ego_planning, pack  # noqa: E402
from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv  # noqa: E402

pytestmark = pytest.mark.env


def collector():
    path = Path(__file__).resolve().parents[2] / "scripts/collect_pointmaze.py"
    spec = importlib.util.spec_from_file_location("collect_pointmaze", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.collect


@pytest.mark.parametrize(
    "view,width,maze,wall_style",
    [("topdown", 4, "u_maze", "uniform")]
    + [
        ("egocentric", 7, maze, style)
        for maze in ("u_maze", "medium")
        for style in ("uniform", "sparse", "dense", "unique")
    ],
)
@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
def test_writer_reader_and_outgoing_actions(
    tmp_path, view, width, maze, wall_style, action_mode, gl_available
):
    if action_mode == "unicycle" and view != "egocentric":
        pytest.skip("unicycle requires egocentric view")
    path = tmp_path / view
    collector()(
        path,
        view=view,
        action_mode=action_mode,
        maze=maze,
        wall_style=wall_style,
        seed=3,
        frames=4,
        frameskip=5,
        render_size=32,
    )
    assert {p.name for p in path.iterdir()} == {
        "states.pth",
        "actions.pth",
        "seq_lengths.pth",
        "obses",
        "manifest.json",
    }
    stored_states = torch.load(path / "states.pth", weights_only=True)
    stored_actions = torch.load(path / "actions.pth", weights_only=True)
    assert stored_states.shape == (1, 4, width)
    assert stored_actions.shape == (1, 4, 10)
    assert torch.load(path / "seq_lengths.pth", weights_only=True).tolist() == [4]
    images = torch.load(path / "obses/episode_000.pth", weights_only=True)
    assert images.shape == (4, 32, 32, 3) and images.dtype == torch.uint8
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["action_low"] == [-1, -1]
    assert manifest["action_high"] == [1, 1]
    assert manifest["action_mode"] == action_mode
    assert manifest["max_turn"] == pytest.approx(np.pi / 10)
    assert manifest["lateral_damping"] == (1.0 if action_mode == "unicycle" else 0.5)
    if action_mode == "unicycle":
        assert manifest["state_columns"][4:] == ["heading", "cos_heading", "sin_heading"]
    assert manifest["wall_style"] == wall_style
    assert manifest["wall_seed"] == 0
    assert manifest["ego_fovy"] == 120
    assert manifest["ego_cam_height"] == 0.3
    assert manifest["agent_radius"] == (0.25 if view == "egocentric" else 0.1)
    assert manifest["ego_cam_back"] == (0.1 if view == "egocentric" else 0.0)
    assert manifest["n_landmarks"] == (4 if maze == "u_maze" else 6)
    if view == "egocentric":
        assert manifest["state_columns"][4] == "heading"
    env = PointMazeAgentEnv(
        view=view, maze=maze, wall_style=wall_style, action_mode=action_mode, render_size=32
    )
    try:
        obs, _ = env.reset(3, stored_states[0, 0].numpy())
        np.testing.assert_allclose(obs["visual"], images[0].numpy(), atol=1)
        _, states = env.step(stored_actions[0, 0].reshape(5, 2).numpy())
        # Unicycle replays from a float32-stored heading that sets the force
        # direction, so rounding enters the dynamics (observed 5.7e-6 over 5 steps).
        atol = 2e-5 if action_mode == "unicycle" else 2e-6
        np.testing.assert_allclose(states[-1], stored_states[0, 1].numpy(), atol=atol)
    finally:
        env.close()
    with pytest.raises(FileExistsError):
        collector()(path)


@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
@pytest.mark.parametrize("radius,back", [(0.1, 0.0), (0.25, 0.2)])
def test_recorded_goal_heading_and_planning_action_width(
    tmp_path, action_mode, radius, back, gl_available
):
    from jepa_agent.agents.base import ObsGoal
    from jepa_agent.data.preprocessor import Preprocessor
    from jepa_agent.envs.vector import SyncVectorAgentEnv
    from jepa_agent.planning.tasks import TaskContext, from_pointmaze_recorded

    for name, seed in (("train", 0), ("valid", 42)):
        collector()(
            tmp_path / name,
            view="egocentric",
            action_mode=action_mode,
            agent_radius=radius,
            ego_cam_back=back,
            seed=seed,
            frames=4,
            render_size=32,
        )
    pack(tmp_path / "train", tmp_path / "valid", tmp_path / "root")
    _, datasets = load_point_maze_ego_planning(
        data_path=str(tmp_path / "root"),
        transform=None,
        num_hist=1,
        num_pred=1,
        frameskip=5,
    )
    dataset = datasets["valid"]
    assert dataset.action_dim == 2 and dataset.actions.shape == (1, 4, 10)
    env = SyncVectorAgentEnv(
        [
            lambda: PointMazeAgentEnv(
                view="egocentric",
                action_mode=action_mode,
                agent_radius=radius,
                ego_cam_back=back,
                render_size=32,
            )
        ]
    )
    try:
        # This source renders recorded poses and never uses action normalization.
        ctx = TaskContext(
            dset=dataset,
            env=env,
            env_name="point_maze",
            preprocessor=Preprocessor(
                dataset.action_mean,
                dataset.action_std,
                dataset.state_mean,
                dataset.state_std,
                dataset.proprio_mean,
                dataset.proprio_std,
                lambda x: x,
            ),
            eval_seed=[1],
            n_evals=1,
            goal_H=5,
            frameskip=5,
            seed=0,
        )
        task = from_pointmaze_recorded(ctx)
        assert task.gt_actions is not None
        assert task.state_g is not None
        assert isinstance(task.goal, ObsGoal)
        assert task.gt_actions.shape == (1, 1, 10)
        matches = np.all(dataset.states[0].numpy() == task.state_g[0], axis=1)
        assert matches.sum() == 1
        assert task.state_g[0, 4] == dataset.states[0, np.flatnonzero(matches)[0], 4]
        obs, states = env.reset([1], task.state_g)
        np.testing.assert_array_equal(states, task.state_g)
        np.testing.assert_array_equal(task.goal.obs["visual"][:, 0], obs["visual"])
        recorded = torch.load(tmp_path / "valid/obses/episode_000.pth", weights_only=True)[
            np.flatnonzero(matches)[0]
        ].numpy()
        # State serialization rounds poses to float32; permit raster rounding.
        assert np.abs(recorded.astype(float) - obs["visual"][0]).mean() < 1
    finally:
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


@pytest.mark.parametrize("action_mode", ["world", "unicycle"])
@pytest.mark.parametrize("radius,back", [(0.1, 0.0), (0.25, 0.2)])
def test_radius_collection_reproducibility(tmp_path, action_mode, radius, back, gl_available):
    kwargs = dict(
        view="egocentric",
        action_mode=action_mode,
        seed=42,
        frames=4,
        render_size=32,
    )
    # Legacy default vs explicit 0.1, or two identically configured r25 datasets.
    first = dict(agent_radius=radius, ego_cam_back=back)
    collector()(tmp_path / "a", **kwargs, **first)
    collector()(tmp_path / "b", **kwargs, agent_radius=radius, ego_cam_back=back)
    for filename in ("states.pth", "actions.pth", "obses/episode_000.pth"):
        np.testing.assert_array_equal(
            torch.load(tmp_path / "a" / filename, weights_only=True).numpy(),
            torch.load(tmp_path / "b" / filename, weights_only=True).numpy(),
        )
    manifest = json.loads((tmp_path / "b/manifest.json").read_text())
    assert manifest["agent_radius"] == radius
    assert manifest["ego_cam_back"] == back
    if radius == 0.25:
        env = PointMazeAgentEnv(view="egocentric", agent_radius=radius, ego_cam_back=back)
        try:
            assert env.env.position_is_clear(np.array(manifest["initial_state"][:2]))
        finally:
            env.close()


@pytest.mark.parametrize("exploration", [None, "reflex_drive", "mixture"])
@pytest.mark.parametrize("forward_only", [False, True])
def test_drive_collection_sequential_manifest_and_replay(
    tmp_path, monkeypatch, exploration, forward_only
):
    from jepa_agent.envs.pointmaze.driving import Drive, DriveConfig, Mixture, ReflexDrive
    from jepa_agent.envs.pointmaze.env import PointMazeEnv

    monkeypatch.setattr(
        PointMazeEnv, "prepare_for_render", lambda self: setattr(self, "return_value", "obs")
    )
    monkeypatch.setattr(PointMazeEnv, "_render_frame", lambda self: np.zeros((32, 32, 3), np.uint8))
    observed = []
    policy_class: type[Drive] | type[ReflexDrive] | type[Mixture]
    if exploration is None:
        policy_class = Drive
    elif exploration == "mixture":
        policy_class = Mixture
    else:
        policy_class = ReflexDrive
    original = policy_class.action

    def track(self, env):
        observed.append(env.data.time)
        return original(self, env)

    monkeypatch.setattr(policy_class, "action", track)
    path = tmp_path / "reflex"
    collector()(
        path,
        view="egocentric",
        exploration=exploration,
        forward_only=forward_only,
        maze_scale=2,
        frames=8,
        frameskip=5,
        render_size=32,
    )
    np.testing.assert_allclose(observed, np.arange(40) * 0.05)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["exploration"] == (exploration or "drive")
    if exploration is None:
        assert manifest["drive"] == DriveConfig(forward_only=forward_only).manifest()
    else:
        assert manifest["reflex_drive"]["innovation_df"] == 3
    assert manifest["diagnostics"]["raw_steps"] == 40
    assert manifest["action_low"] == ([0, -1] if forward_only else [-1, -1])
    actions = torch.load(path / "actions.pth", weights_only=True)[0].reshape(-1, 5, 2).numpy()
    states = torch.load(path / "states.pth", weights_only=True)[0].numpy()
    assert np.all(actions >= manifest["action_low"]) and np.all(actions <= [1, 1])
    env = PointMazeAgentEnv(
        view="egocentric", maze_scale=2, render_size=32, forward_only=forward_only
    )
    try:
        env.reset(0, states[0])
        _, replay = env.step(actions[0])
        np.testing.assert_allclose(replay[-1], states[1], atol=2e-5)
    finally:
        env.close()


@pytest.mark.parametrize("exploration", ["drive", "unknown", "reflex_drive"])
def test_invalid_exploration_is_rejected_before_env_creation(tmp_path, exploration):
    with pytest.raises(ValueError):
        collector()(tmp_path / "invalid", exploration=exploration)
    assert not (tmp_path / "invalid").exists()
