"""PlanEvaluator: the success-verdict seam of eval_actions."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.evaluator import PlanEvaluator  # noqa: E402


@pytest.fixture
def setup():
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(2)])
    seeds = [0, 1]
    init_states = np.array([[0.0, 0.0], [0.0, 0.0]])
    goal_states = np.array([[5.0, 0.0], [5.0, 0.0]])  # far: final-state scoring fails
    obs_0_flat, state_0 = env.prepare(seeds, init_states)
    obs_g_flat, state_g = env.prepare(seeds, goal_states)
    evaluator = PlanEvaluator(
        obs_0={k: np.expand_dims(v, 1) for k, v in obs_0_flat.items()},
        obs_g={k: np.expand_dims(v, 1) for k, v in obs_g_flat.items()},
        state_0=state_0,
        state_g=state_g,
        env=env,
        wm=ph.LinearWorldModel(),
        frameskip=1,
        seed=seeds,
        preprocessor=ph.make_preprocessor(),
        n_plot_samples=1,
        decode_for_viz=False,
    )
    yield evaluator
    env.close()


def test_default_scores_the_final_state(setup):
    actions = torch.zeros(2, 3, 2)  # stay at the origin, far from the goal
    logs, successes, _, _ = setup.eval_actions(actions)
    assert logs["success_rate"] == 0.0
    assert not successes.any()


def test_episode_verdicts_override_final_state_scoring(setup):
    """The agent loop detects success at every env step (sticky); a
    reach-then-leave episode must stay a success even though the frame at
    action_len fails the criterion."""
    actions = torch.zeros(2, 3, 2)
    logs, successes, _, _ = setup.eval_actions(actions, successes=np.array([True, False]))
    assert logs["success_rate"] == 0.5
    assert successes.tolist() == [True, False]


def test_final_eval_persists_latent_trajectories(setup, tmp_path, monkeypatch):
    """save_video (the final eval) also writes the latents behind the plots."""
    monkeypatch.chdir(tmp_path)
    actions = torch.zeros(2, 3, 2)
    setup.eval_actions(actions, save_video=True, filename="output_final")
    z = np.load(tmp_path / "output_final_latents.npz")
    n = setup.n_plot_samples
    assert z["e_z"].shape[0] == n and z["e_z"].shape[1] == 3 * setup.frameskip + 1
    assert z["i_z"].shape[0] == n and z["i_z"].shape[2:] == z["e_z"].shape[2:]
    assert z["goal_z"].shape == (n, 1, *z["e_z"].shape[2:])
    assert z["e_z"].dtype == np.float16 and z["successes"].shape == (n,)
    assert z["exec_actions"].shape == (n, 3 * setup.frameskip, 2)


def test_save_latents_false_skips_the_dump(setup, tmp_path, monkeypatch):
    """save_latents=false skips the latent dump and its extra encoder passes."""
    monkeypatch.chdir(tmp_path)
    setup.save_latents = False
    actions = torch.zeros(2, 3, 2)
    setup.eval_actions(actions, save_video=True, filename="output_final")
    assert not (tmp_path / "output_final_latents.npz").exists()
