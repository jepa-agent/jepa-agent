import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.evaluator import PlanEvaluator  # noqa: E402
from jepa_agent.planning.objectives import create_objective_fn  # noqa: E402
from jepa_agent.planning.planners.cem import CEMPlanner  # noqa: E402
from jepa_agent.planning.planners.gd import GDPlanner  # noqa: E402
from jepa_agent.planning.planners.mpc import MPCPlanner  # noqa: E402

SUB_PLANNER_CFG = {
    "_target_": "planning_helpers.ScriptedSubPlanner",
    "horizon": 3,
    "max_step": 0.6,
    "push_when_done": True,
}


def make_obs(proprios):
    """(b, 2) positions -> single-frame obs dict."""
    proprios = np.asarray(proprios, dtype=np.float32)
    b = proprios.shape[0]
    return {
        "visual": np.zeros((b, 1, ph.RENDER, ph.RENDER, 3), dtype=np.uint8),
        "proprio": proprios[:, None, :],
    }


def test_gd_converges_to_goal():
    torch.manual_seed(0)
    starts = [[0.0, 0.0], [0.5, -0.5]]
    goals = [[1.0, 0.0], [0.0, 1.0]]
    planner = GDPlanner(
        horizon=4,
        action_noise=0.0,
        sample_type="randn",
        lr=0.2,
        opt_steps=60,
        eval_every=-1,
        wm=ph.LinearWorldModel(),
        action_dim=2,
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        evaluator=None,
        wandb_run=None,
        log_filename=None,
    )
    actions, action_len = planner.plan(make_obs(starts), make_obs(goals))
    assert actions.shape == (2, 4, 2)
    assert np.all(action_len == np.inf)
    finals = torch.tensor(starts) + actions.detach().sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.1)


def test_gd_warm_start_keeps_prefix_length():
    torch.manual_seed(0)
    planner = GDPlanner(
        horizon=4,
        action_noise=0.0,
        sample_type="randn",
        lr=0.0,
        opt_steps=1,
        eval_every=-1,
        wm=ph.LinearWorldModel(),
        action_dim=2,
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        evaluator=None,
        wandb_run=None,
        log_filename=None,
    )
    warm = torch.full((1, 2, 2), 0.25)
    actions = planner.init_actions(make_obs([[0.0, 0.0]]), warm)
    assert actions.shape == (1, 4, 2)
    assert torch.equal(actions[:, :2], warm)


def test_cem_converges_to_goal():
    torch.manual_seed(0)
    starts = [[0.0, 0.0]]
    goals = [[0.8, -0.4]]
    planner = CEMPlanner(
        horizon=3,
        topk=5,
        num_samples=40,
        var_scale=1.0,
        opt_steps=20,
        eval_every=-1,
        wm=ph.LinearWorldModel(),
        action_dim=2,
        objective_fn=create_objective_fn(alpha=1.0, base=1.0, mode="last"),
        preprocessor=ph.make_preprocessor(),
        evaluator=None,
        wandb_run=None,
        log_filename=None,
    )
    actions, _ = planner.plan(make_obs(starts), make_obs(goals))
    assert actions.shape == (1, 3, 2)
    finals = torch.tensor(starts) + actions.sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goals), atol=0.3)


class RecordingMPC(MPCPlanner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback_calls = []

    def _post_env_feedback(self, taken_actions, e_obses):
        self.feedback_calls.append(
            (taken_actions.clone(), {k: v.shape for k, v in e_obses.items()})
        )
        return {"extra_metric": 1.0}


def make_mpc(tmp_path, planner_cls=MPCPlanner, n_taken_actions=1, max_iter=6):
    """Two samples: one a small step from its goal, one needing two replans."""
    init_states = np.array([[0.7, 0.0], [0.0, 0.0]])
    goal_states = np.array([[1.0, 0.0], [1.2, 0.0]])
    n = len(init_states)
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(n)])
    seeds = list(range(n))
    obs_0_flat, state_0 = env.prepare(seeds, init_states)
    obs_g_flat, state_g = env.prepare(seeds, goal_states)
    obs_0 = {k: np.expand_dims(v, 1) for k, v in obs_0_flat.items()}
    obs_g = {k: np.expand_dims(v, 1) for k, v in obs_g_flat.items()}

    wm = ph.LinearWorldModel()
    preprocessor = ph.make_preprocessor()
    evaluator = PlanEvaluator(
        obs_0=obs_0,
        obs_g=obs_g,
        state_0=state_0,
        state_g=state_g,
        env=env,
        wm=wm,
        frameskip=1,
        seed=seeds,
        preprocessor=preprocessor,
        n_plot_samples=1,
        decode_for_viz=False,
    )
    planner = planner_cls(
        max_iter=max_iter,
        n_taken_actions=n_taken_actions,
        sub_planner=dict(SUB_PLANNER_CFG),
        wm=wm,
        env=env,
        action_dim=2,
        objective_fn=None,
        preprocessor=preprocessor,
        evaluator=evaluator,
        wandb_run=None,
        log_filename=str(tmp_path / "logs.json"),
    )
    return planner, obs_0, obs_g, init_states, goal_states


def test_mpc_loop_success_mask_and_warm_start(tmp_path):
    planner, obs_0, obs_g, init_states, goal_states = make_mpc(tmp_path)
    actions, action_len = planner.plan(obs_0, obs_g)

    # sample 0 succeeds after 1 iteration, sample 1 after 2
    assert actions.shape == (2, 2, 2)
    assert np.array_equal(action_len, [1.0, 2.0])
    assert np.all(planner.is_success)

    # success mask: sample 0's post-success action must be zeroed even though
    # the scripted sub-planner keeps pushing once a sample sits on its goal
    assert torch.all(actions[0, 1] == 0)
    assert not torch.all(actions[1, 1] == 0)

    # replaying the returned actions lands both samples on their goals
    finals = torch.tensor(init_states, dtype=torch.float32) + actions.sum(dim=1)
    assert torch.allclose(finals, torch.tensor(goal_states, dtype=torch.float32), atol=1e-5)

    # warm start: the second replan receives the unexecuted tail of the first
    sub = planner.sub_planner
    assert [c["step"] for c in sub.calls] == [0, 1]
    assert sub.calls[0]["warm_start"] is None
    warm = sub.calls[1]["warm_start"]
    assert warm.shape == (2, 2, 2)  # horizon 3 minus 1 taken action
    assert torch.all(warm == 0)

    # evaluator init conditions restored after planning
    _obs_now, state_now = planner.evaluator.get_init_cond()
    assert np.array_equal(state_now, init_states)


def test_mpc_feedback_hook_and_logs(tmp_path):
    planner, obs_0, obs_g, _, _ = make_mpc(tmp_path, planner_cls=RecordingMPC)
    planner.plan(obs_0, obs_g)

    assert len(planner.feedback_calls) == 2
    taken, shapes = planner.feedback_calls[0]
    assert taken.shape == (2, 1, 2)
    # cumulative env rollout: iter 0 executed 1 action -> 2 frames
    assert shapes["visual"] == (2, 2, ph.RENDER, ph.RENDER, 3)

    lines = [json.loads(line) for line in (tmp_path / "logs.json").read_text().splitlines()]
    assert len(lines) == 2
    assert all("extra_metric" in line for line in lines)
    assert lines[0]["mpc/success_rate"] == 0.5
    assert lines[1]["mpc/success_rate"] == 1.0


def test_mpc_respects_max_iter(tmp_path):
    planner, obs_0, obs_g, _, _ = make_mpc(tmp_path, max_iter=1)
    actions, action_len = planner.plan(obs_0, obs_g)
    assert actions.shape == (2, 1, 2)
    assert np.array_equal(planner.is_success, [True, False])
    assert action_len[0] == 1.0 and action_len[1] == np.inf
