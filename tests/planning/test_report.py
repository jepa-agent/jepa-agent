"""Reports read the episode ledger: metrics at the reach step, artifacts from
the kept env-stride frames; nothing re-executes the env."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.episode import BatchEpisode  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.report import (  # noqa: E402
    save_episodes,
    save_latents,
    save_video,
    summarize,
)

SEEDS = [0, 1]


def make_episode(goal_states, keep_frames=False, budget_replans=3):
    """Two point-mass rows starting at the origin, goals bound; returns the
    episode plus the goal observations (rendered before the episode's reset)."""
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(2)])
    goals = np.asarray(goal_states, dtype=np.float64)
    obs_g, _ = env.reset(SEEDS, goals)
    obs_g = {key: val[:, None] for key, val in obs_g.items()}
    obs_0, _ = env.reset(SEEDS, np.zeros((2, 2)))
    obs_0 = {key: val[:, None] for key, val in obs_0.items()}
    episode = BatchEpisode(
        env,
        obs_0,
        ph.make_action_spec(),
        tasks=goals,
        budget_replans=budget_replans,
        n_taken_fs_actions=1,
        keep_env_stride_frames=keep_frames,
    )
    return episode, obs_g


def test_summarize_reads_metrics_at_the_end_of_the_reach_block():
    # row 0's goal is one step away, row 1's is five away
    episode, _ = make_episode([[1.0, 0.0], [5.0, 0.0]])
    episode.step(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]))  # row 0 reaches at env step 1
    episode.step(torch.tensor([[[3.0, 0.0]]]), episode_idx=np.array([1]))  # row 1 moves to 4
    logs = summarize(episode)
    assert logs["success_rate"] == 0.5
    # row 0: state_dist at the end of its reach block (step 1) = 0; row 1: at its last step = 1
    assert logs["mean_state_dist"] == pytest.approx(0.5)
    assert episode.metrics["state_dist"].shape == (2, 3)  # (B, budget_env_steps)


def test_summarize_before_any_step_is_success_rate_only():
    episode, _ = make_episode([[1.0, 0.0], [5.0, 0.0]])
    assert summarize(episode) == {"success_rate": 0.0, "success_rate_any_env_step": 0.0}


def test_env_frames_are_opt_in():
    episode, _ = make_episode([[5.0, 0.0], [5.0, 0.0]])
    episode.step(torch.zeros(2, 1, 2))
    with pytest.raises(RuntimeError, match="keep_env_stride_frames"):
        _ = episode.env_frames
    kept, _ = make_episode([[5.0, 0.0], [5.0, 0.0]], keep_frames=True)
    kept.step(torch.ones(2, 1, 2))
    kept.step(torch.ones(2, 1, 2))
    frames = kept.env_frames
    assert frames["visual"].shape == (2, 3, ph.RENDER, ph.RENDER, 3)  # obs_0 + 2 env steps
    assert np.allclose(frames["proprio"][:, -1], 2.0)


def test_save_latents_writes_the_ledger_and_the_imagination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    episode, obs_g = make_episode([[5.0, 0.0], [5.0, 0.0]], keep_frames=True)
    for _ in range(3):
        episode.step(torch.zeros(2, 1, 2))
    save_latents(
        episode,
        obs_g,
        ph.LinearWorldModel(),
        ph.make_preprocessor(),
        filename="output_final",
        n_plot_samples=1,
    )
    z = np.load(tmp_path / "output_final_latents.npz")
    assert z["e_z"].shape[:2] == (1, 4)  # T_env + 1 frames
    assert z["i_z"].shape[0] == 1 and z["i_z"].shape[2:] == z["e_z"].shape[2:]
    assert z["goal_z"].shape == (1, 1, *z["e_z"].shape[2:])
    assert z["e_z"].dtype == np.float16 and z["successes"].shape == (1,)
    assert z["exec_actions"].shape == (1, 3, 2) and int(z["frameskip"]) == 1


def test_save_video_is_a_no_op_without_a_decoder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    episode, obs_g = make_episode([[5.0, 0.0], [5.0, 0.0]], keep_frames=True)
    episode.step(torch.zeros(2, 1, 2))
    save_video(
        episode,
        obs_g,
        ph.LinearWorldModel(),
        ph.make_preprocessor(),
        filename="output_final",
        n_plot_samples=1,
    )
    assert not list(tmp_path.iterdir())


def test_pose_diagnostics_use_final_state_even_after_first_success():
    episode, _ = make_episode([[1.0, 0.0], [20.0, 0.0]])
    episode.step(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]))
    # Row 0 reached in the first block; only the still-active row is addressed next.
    episode.step(torch.tensor([[[1.0, 0.0]]]))
    episode.metrics.update(
        heading_error=np.array([[0.0, np.pi, 0.0], [0.0, np.pi / 2, 0.0]]),
        position_success=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        strict_position_success=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        pose_success_30deg=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    logs = summarize(episode)
    assert logs["success_rate"] == 0.5
    for aggregate in ("mean", "median"):
        assert logs[f"{aggregate}_heading_error"] == pytest.approx(3 * np.pi / 4)
        assert logs[f"{aggregate}_position_success"] == 0.5
        assert logs[f"{aggregate}_strict_position_success"] == 0.5
        assert logs[f"{aggregate}_pose_success_30deg"] == 0
    assert "median_state_dist" not in logs


def test_rollout_compare_lays_camera_views_side_by_side(tmp_path):
    """Simulator, decoder and goal frames of two views stacked on the channel axis plot
    as RGB frames twice as wide, in the video and in the grid."""
    import imageio.v2 as imageio

    from jepa_agent.planning.report import _plot_rollout_compare

    n, t_fs, frameskip, h, w = 1, 2, 2, 16, 16
    e_visuals = torch.rand(n, t_fs * frameskip + 1, 6, h, w)
    i_visuals = torch.rand(n, t_fs + 1, 6, h, w)
    goal = torch.rand(n, 1, 6, h, w)
    out = tmp_path / "rollout"
    _plot_rollout_compare(
        e_visuals, i_visuals, goal, np.array([True]), frameskip, str(out), (0, 0, 0)
    )
    columns = t_fs + 1 + 1  # the frames at the fs stride, then the goal
    grid = imageio.imread(f"{out}.png")
    assert grid.shape == (2 * (h + 2) + 2, columns * (2 * w + 2) + 2, 3)
    frame = imageio.mimread(f"{out}_0_success.mp4")[0]
    assert frame.shape[:2] == (2 * h, 2 * 2 * w)  # simulator | goal over decoder | goal


def test_save_episodes_writes_every_row_and_replays_to_the_same_states(tmp_path):
    """episodes.npz covers every row, and its raw env actions replayed from the
    start states land where the episode did."""
    episode, _ = make_episode([[1.0, 0.0], [5.0, 0.0]])
    episode.step(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]))  # row 0 reaches at env step 1
    episode.step(torch.tensor([[[3.0, 0.0]]]), episode_idx=np.array([1]))  # row 1 moves to 4
    path = tmp_path / "episodes.npz"
    save_episodes([episode], str(path))
    saved = np.load(path)
    assert saved["actions"].shape == (2, 3, 2)  # (rows, budget fs actions, action_dim)
    assert saved["num_fs_actions"].tolist() == [2, 2]
    assert np.isnan(saved["actions"][:, 2:]).all() and np.isnan(saved["exec_actions"][:, 2:]).all()
    assert np.array_equal(saved["actions"][:, :2], episode.executed.numpy())
    assert saved["success"].tolist() == [True, False]
    assert saved["success_any_env_step"].tolist() == [True, False]
    assert saved["env_steps_to_success"].tolist() == [1.0, np.inf]
    assert saved["env_steps_to_success_any_env_step"].tolist() == [1.0, np.inf]
    assert int(saved["frameskip"]) == 1 and str(saved["success_check"]) == "block_end"
    # replay: the same start states and the saved raw actions end in the same states
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(2)])
    env.reset(SEEDS, np.zeros((2, 2)))
    obs, _ = env.step(saved["exec_actions"][:, :2])
    assert np.array_equal(obs["proprio"][:, -1], episode.last_obs["proprio"][:, 0])
    env.close()


def test_save_episodes_stacks_per_sample_episodes_of_different_lengths(tmp_path):
    """A per-sample run is one batch-1 episode per task; rows keep task order and
    a shorter episode is NaN past what it executed."""

    def one_row(goal, blocks):
        env = SyncVectorAgentEnv([ph.DummyAgentEnv])
        goals = np.asarray([goal], dtype=np.float64)
        obs_0, _ = env.reset(SEEDS[:1], np.zeros((1, 2)))
        episode = BatchEpisode(
            env,
            {key: val[:, None] for key, val in obs_0.items()},
            ph.make_action_spec(),
            tasks=goals,
            budget_replans=3,
            n_taken_fs_actions=1,
        )
        for _ in range(blocks):
            episode.step(torch.tensor([[[1.0, 0.0]]]))
        return episode

    episodes = [one_row([1.0, 0.0], 1), one_row([5.0, 0.0], 3)]
    path = tmp_path / "episodes.npz"
    save_episodes(episodes, str(path))
    saved = np.load(path)
    assert saved["num_fs_actions"].tolist() == [1, 3]
    assert np.isnan(saved["actions"][0, 1:]).all() and not np.isnan(saved["actions"][1]).any()
    assert saved["success"].tolist() == [True, False]
