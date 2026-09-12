import copy
import csv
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

from jepa_agent.envs.config import EnvConfig  # noqa: E402
from jepa_agent.envs.corruption import CorruptionWrapper  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.modalities import Modality  # noqa: E402
from jepa_agent.planning.planners.gd import GDPlanner  # noqa: E402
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
    "name": "gd",  # config-group label; the session strips it
    "horizon_env_steps": None,  # -> goal_H
    "action_noise": 0.0,
    "sample_type": "randn",
    "lr": 0.2,
    "opt_steps": 60,
}

SCRIPTED_CFG = {
    "_target_": "planning_helpers.ScriptedSubPlanner",
    "horizon_env_steps": 4,
    "max_step": 0.6,
}

FROZEN_AGENT_CFG = {
    "name": "planner",
    "n_taken_env_steps": None,  # -> the full planned horizon
    "per_sample": False,
    "reuse_actions": True,
    "adapt": None,
}


def make_cfg(**overrides):
    cfg = {
        "seed": 3,
        "n_evals": N_EVALS,
        "task_source": "dset",
        "goal_H": 3,
        "max_replans": 1,
        "agent": copy.deepcopy(FROZEN_AGENT_CFG),
        "planner": copy.deepcopy(GD_CFG),
        "objective": OBJECTIVE_CFG,
        "n_plot_samples": 1,
        "decode_for_viz": False,
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def env():
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(N_EVALS)])
    yield env
    env.close()


def test_session_gd_open_loop_end_to_end(env, tmp_path, monkeypatch):
    """max_replans=1 with the full-horizon agent is the open-loop protocol."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    session = PlanningSession(
        make_cfg(),
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.planner.horizon_fs_actions == 3  # horizon_env_steps null -> goal_H
    assert session.agent.n_taken_fs_actions == 3  # n_taken null -> full horizon
    assert session.eval_seed == [1, 4]  # seed * n + 1
    assert (tmp_path / "task_spec.npz").exists()

    logs = session.perform_planning()
    # dataset goals are a few small steps away; GD on the exact linear model solves them
    assert logs["final_eval/success_rate"] == 1.0
    assert (tmp_path / "logs.json").exists()
    entry = json.loads((tmp_path / "logs.json").read_text().splitlines()[-1])
    assert entry["final_eval/success_rate"] == 1.0


def test_session_agent_wiring_and_frameskip(env, tmp_path, monkeypatch):
    """Config-key units: horizon_env_steps and n_taken_env_steps divide by
    frameskip exactly; the agent drives the flat planner directly."""
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    cfg = make_cfg(
        task_source="random_state",
        goal_H=4,
        max_replans=3,
        planner=copy.deepcopy(SCRIPTED_CFG),
        agent={**copy.deepcopy(FROZEN_AGENT_CFG), "n_taken_env_steps": 2},
    )
    cfg_before = copy.deepcopy(cfg)
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=2,
    )
    assert cfg == cfg_before  # caller's dict untouched

    assert isinstance(session.planner, ph.ScriptedSubPlanner)
    assert session.planner.horizon_fs_actions == 2  # 4 env steps / frameskip
    assert session.agent.n_taken_fs_actions == 1  # 2 env steps / frameskip
    assert session.agent.planner is session.planner  # no adapter in between
    assert session.max_replans == 3
    assert not session.per_sample and session.adaptation is None
    # pure optimizer: the planner has no env access; the frozen arm gets blue
    assert not hasattr(session.planner, "evaluator")
    assert session.planner.action_spec is session.action_spec
    assert session.tag_color == (44, 96, 206)
    # action_dim is the frameskip-flattened env action dim
    assert session.action_dim == 4 and session.action_spec.action_dim == 4
    assert np.array_equal(session.task_spec.state_0.shape, (N_EVALS, 2))


def test_session_rejects_misaligned_env_step_counts(env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    cfg = make_cfg(task_source="random_state", planner=copy.deepcopy(SCRIPTED_CFG))
    cfg["planner"]["horizon_env_steps"] = 3  # not divisible by frameskip=2
    with pytest.raises(ValueError, match="not divisible by frameskip"):
        PlanningSession(
            cfg,
            wm=ph.LinearWorldModel(),
            dset=ph.DummyDset(traj_len=8),
            env=env,
            environment=EnvConfig(name="dummy"),
            frameskip=2,
        )


def test_session_per_sample_adaptation_end_to_end(env, tmp_path, monkeypatch):
    """The paper protocol through the session: batch-1 episodes over sub_env
    views, adaptation between replans, weights restored before the final eval,
    per-replan records and adaptation losses on disk."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    wm = ph.make_tiny_world_model()
    cfg = make_cfg(
        max_replans=4,
        planner={**copy.deepcopy(SCRIPTED_CFG), "horizon_env_steps": 2},
        agent={
            "name": "adajepa",
            "n_taken_env_steps": 1,
            "per_sample": True,
            "reuse_actions": True,
            "adapt": {"lr": 1e-3, "steps": 1, "replay_buffer": "recent2"},
        },
    )
    session = PlanningSession(
        cfg,
        wm=wm,
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    assert session.per_sample and session.adaptation is not None
    assert session.tag_color == (214, 58, 46)  # adaptive arm: red
    trainer = session.adaptation.trainer
    snapshot = [
        p.detach().clone()
        for p in list(trainer._ada_predictor_params) + list(trainer._ada_encoder_params)
    ]

    logs = session.perform_planning()
    assert logs["final_eval/success_rate"] == 1.0

    # weights restored before the final eval: the model leaves as it entered
    assert all(
        torch.equal(p, s)
        for p, s in zip(
            list(trainer._ada_predictor_params) + list(trainer._ada_encoder_params),
            snapshot,
            strict=True,
        )
    )

    # per-replan records: one line per (sample, replan), success carried forward
    records = [
        json.loads(line) for line in (tmp_path / "per_iter_logs.json").read_text().splitlines()
    ]
    assert {rec["sample_idx"] for rec in records} == set(range(N_EVALS))
    assert all("adajepa/pred_loss" in rec for rec in records)
    assert all("adajepa/step_losses" not in rec for rec in records)  # CSV-only
    assert records[-1]["success"] is True

    with open(tmp_path / "adajepa_losses.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records)  # one adaptation step per replan
    assert set(rows[0]) == {"sample_idx", "mpc_iter", "adajepa_step", "loss"}

    # the success-over-replans curve lands in logs.json before the final entry
    entries = [json.loads(line) for line in (tmp_path / "logs.json").read_text().splitlines()]
    curve = [e for e in entries if "mpc/success_rate" in e]
    assert curve and curve[-1]["mpc/success_rate"] == 1.0


class NoisyRecordingEnv(CorruptionWrapper):
    """Fresh salt-and-pepper noise on every frame, remembering every frame its
    ``reset`` emitted."""

    def __init__(self):
        super().__init__(ph.DummyAgentEnv(), corruption="snp5", seed=None)
        self.reset_obs: list[dict[Modality, np.ndarray]] = []

    def reset(self, seed, state, **params):
        obs, state_0 = super().reset(seed, state, **params)
        self.reset_obs.append(obs)
        return obs, state_0


@pytest.mark.parametrize("per_sample", [False, True])
def test_episode_starts_from_the_frame_the_live_env_emitted(tmp_path, monkeypatch, per_sample):
    """A replaying task source resets the env to the start once to render its
    replay; under fresh-noise corruption that frame differs from the one the
    episode's own reset emits, and the agent must start from the latter."""
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    env = SyncVectorAgentEnv([NoisyRecordingEnv for _ in range(N_EVALS)])
    cfg = make_cfg(
        task_source="dset",
        max_replans=1,
        planner=copy.deepcopy(SCRIPTED_CFG),
        agent={**copy.deepcopy(FROZEN_AGENT_CFG), "per_sample": per_sample},
    )
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    session.perform_planning()
    for i, episode in enumerate(session.episodes):
        rows = range(N_EVALS) if not per_sample else [i]
        for row, member in zip(rows, [env.envs[r] for r in rows], strict=True):
            assert isinstance(member, NoisyRecordingEnv)
            first = episode.observed[Modality.VISUAL][row if not per_sample else 0, 0]
            source_render, episode_render = (
                member.reset_obs
            )  # the source's reset, then the episode's
            assert np.array_equal(first, episode_render[Modality.VISUAL])
            assert not np.array_equal(first, source_render[Modality.VISUAL])
    env.close()


def test_session_accepts_omegaconf(env, tmp_path, monkeypatch):
    omegaconf = pytest.importorskip("omegaconf")
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    cfg = omegaconf.OmegaConf.create(make_cfg(seed=1, task_source="random_state", goal_H=2))
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.goal_H == 2


def test_saved_task_reuses_seeds_and_converts_raw_demonstrations(env, tmp_path, monkeypatch):
    from jepa_agent.planning.tasks import TaskSpec

    monkeypatch.chdir(tmp_path)
    random.seed(0)
    first = PlanningSession(
        make_cfg(n_plot_samples=0),
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    first.task_spec.seeds = [123, 456]
    task_path = tmp_path / "source.npz"
    first.task_spec.save(task_path, save_trajectories=True)
    stats = ph.DummyDset(traj_len=8)
    stats.action_mean = torch.tensor([0.1, -0.2])
    stats.action_std = torch.tensor([2.0, 3.0])
    cfg = make_cfg(
        task_source="file",
        task_spec_path=str(task_path),
        seed=999,
        debug_dset_init=True,
        n_plot_samples=0,
        planner={**GD_CFG, "opt_steps": 0},
    )
    second = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=stats,
        env=env,
        environment=EnvConfig(name="dummy"),
        frameskip=1,
    )
    assert second.eval_seed == [123, 456]
    second.perform_planning()
    assert second.agent.initial_warm_start is not None
    reference_actions = TaskSpec.load(task_path, load_trajectories=True).reference_actions
    assert reference_actions is not None
    np.testing.assert_allclose(
        second.action_spec.to_env(second.agent.initial_warm_start),
        reference_actions,
        atol=1e-6,
    )
