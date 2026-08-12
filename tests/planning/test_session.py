import copy
import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.planners.gd import GDPlanner  # noqa: E402
from jepa_agent.planning.planners.mpc import MPCPlanner  # noqa: E402
from jepa_agent.planning.session import PlanningSession  # noqa: E402

N_EVALS = 2

OBJECTIVE_CFG = {
    "_target_": "jepa_agent.planning.objectives.create_objective_fn",
    "alpha": 1.0,
    "base": 1.0,
    "mode": "last",
}

GD_CFG = {
    "_target_": "jepa_agent.planning.planners.gd.GDPlanner",
    "horizon": 3,
    "action_noise": 0.0,
    "sample_type": "randn",
    "lr": 0.2,
    "opt_steps": 60,
    "eval_every": -1,
}

MPC_CFG = {
    "_target_": "jepa_agent.planning.planners.mpc.MPCPlanner",
    "max_iter": 3,
    "n_taken_actions": 2,
    "reuse_actions": True,
    "sub_planner": {
        "_target_": "planning_helpers.ScriptedSubPlanner",
        "horizon": 4,
        "max_step": 10.0,
    },
}


@pytest.fixture
def env():
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS)])
    yield env
    env.close()


def test_session_gd_end_to_end(env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    cfg = {
        "seed": 3,
        "n_evals": N_EVALS,
        "goal_source": "dset",
        "goal_H": 3,
        "planner": GD_CFG,
        "objective": OBJECTIVE_CFG,
        "n_plot_samples": 1,
        "decode_for_viz": False,
    }
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.planner.horizon == 3
    assert session.eval_seed == [1, 4]  # seed * n + 1
    assert (tmp_path / "plan_targets.pkl").exists()

    logs = session.perform_planning()
    # dataset goals are a few small steps away; GD on the exact linear model solves them
    assert logs["final_eval/success_rate"] == 1.0
    assert (tmp_path / "logs.json").exists()
    entry = json.loads((tmp_path / "logs.json").read_text().splitlines()[-1])
    assert entry["final_eval/success_rate"] == 1.0


def test_session_mpc_wiring_and_frameskip(env, tmp_path, monkeypatch):
    """The MPC path: sub_planner reaches MPCPlanner as config (no mutation of the
    caller's cfg), horizons are divided by frameskip, wiring is shared."""
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    cfg = {
        "seed": 0,
        "n_evals": N_EVALS,
        "goal_source": "random_state",
        "goal_H": 4,
        "planner": copy.deepcopy(MPC_CFG),
        "objective": OBJECTIVE_CFG,
        "n_plot_samples": 1,
        "decode_for_viz": False,
    }
    cfg_before = copy.deepcopy(cfg)
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=2,
    )
    assert cfg == cfg_before  # config-mutation fix: caller's dict untouched

    planner = session.planner
    assert isinstance(planner, MPCPlanner)
    assert planner.n_taken_actions == 1  # 2 env steps / frameskip
    assert isinstance(planner.sub_planner, ph.ScriptedSubPlanner)
    assert planner.sub_planner.horizon == 2  # 4 env steps / frameskip
    assert planner.horizon == 2  # goal_H / frameskip, set post-init
    # shared wiring: one evaluator, sub-planner does not dump logs itself
    assert planner.evaluator is session.evaluator
    assert planner.sub_planner.evaluator is session.evaluator
    assert planner.log_filename == "logs.json"
    assert planner.sub_planner.log_filename is None
    # frozen arm gets the blue viz tag
    assert session.evaluator.viz_tag_color == (44, 96, 206)
    # action_dim is the frameskip-flattened env action dim
    assert session.action_dim == 4
    assert np.array_equal(session.targets.state_0.shape, (N_EVALS, 2))


def test_session_accepts_omegaconf(env, tmp_path, monkeypatch):
    omegaconf = pytest.importorskip("omegaconf")
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    cfg = omegaconf.OmegaConf.create(
        {
            "seed": 1,
            "n_evals": N_EVALS,
            "goal_source": "random_state",
            "goal_H": 2,
            "planner": GD_CFG,
            "objective": OBJECTIVE_CFG,
            "n_plot_samples": 1,
            "decode_for_viz": False,
        }
    )
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.goal_H == 2
