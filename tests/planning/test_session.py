import copy
import csv
import json
import random
from typing import ClassVar

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.agents.episode import SuccessCheck  # noqa: E402
from jepa_agent.envs.corruption import CorruptionWrapper  # noqa: E402
from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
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
        env_name="dummy",
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.planner.horizon_fs_actions == 3  # horizon_env_steps null -> goal_H
    assert session.agent.n_taken_fs_actions == 3  # n_taken null -> full horizon
    assert session.success_check is SuccessCheck.BLOCK_END  # the DINO-WM protocol, by default
    assert session.eval_seed == [1, 4]  # seed * n + 1
    assert (tmp_path / "task_spec.npz").exists()  # saved although the loader's params are tensors
    assert all(isinstance(p["wall_location"], int) for p in session.task_spec.params)

    logs = session.perform_planning()
    # dataset goals are a few small steps away; GD on the exact linear model solves them
    assert logs["final_eval/success_rate"] == 1.0
    assert (tmp_path / "logs.json").exists()
    entry = json.loads((tmp_path / "logs.json").read_text().splitlines()[-1])
    assert entry["final_eval/success_rate"] == 1.0
    assert entry["final_eval/success_rate_any_env_step"] == 1.0
    # every episode's actions and verdicts, one row per task of task_spec.npz
    saved = np.load(tmp_path / "episodes.npz")
    assert saved["exec_actions"].shape[:2] == (N_EVALS, 3)
    assert saved["success"].all() and saved["success_any_env_step"].all()


def test_session_save_episodes_off_leaves_no_file(env, tmp_path, monkeypatch):
    """Off writes nothing, and removes a file an earlier run left in the
    directory: its rows would not belong to this run's task_spec.npz."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "episodes.npz").write_bytes(b"an earlier run's")
    session = PlanningSession(
        make_cfg(save_episodes=False),
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    session.perform_planning()
    assert not (tmp_path / "episodes.npz").exists()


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
        success_check="every_env_step",
    )
    cfg_before = copy.deepcopy(cfg)
    session = PlanningSession(
        cfg,
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=2,
    )
    assert cfg == cfg_before  # caller's dict untouched

    assert isinstance(session.planner, ph.ScriptedSubPlanner)
    assert session.planner.horizon_fs_actions == 2  # 4 env steps / frameskip
    assert session.agent.n_taken_fs_actions == 1  # 2 env steps / frameskip
    assert session.agent.planner is session.planner  # no adapter in between
    assert session.max_replans == 3
    assert session.success_check is SuccessCheck.EVERY_ENV_STEP  # the config spelling parses
    assert not session.per_sample and session.adaptation is None
    # pure optimizer: the planner has no env access; the frozen arm gets blue
    assert not hasattr(session.planner, "evaluator")
    assert session.planner.action_spec is session.action_spec
    assert session.tag_color == (44, 96, 206)
    # action_dim is the frameskip-flattened env action dim
    assert session.action_dim == 4 and session.action_spec.action_dim == 4
    assert np.array_equal(session.task_spec.state_0.shape, (N_EVALS, 2))


def test_session_streams_each_replan_as_it_finishes(env, tmp_path, monkeypatch):
    """Per-replan records and a batched run's success curve are on disk as each
    replan finishes (a long or interrupted run shows its progress), equal to the
    end-of-run ledger; a stale per_iter_logs.json from an earlier run is dropped."""
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    per_iter = tmp_path / "per_iter_logs.json"
    per_iter.write_text('{"stale": true}\n')
    session = PlanningSession(
        make_cfg(
            task_source="random_state",
            goal_H=4,
            max_replans=4,
            planner={**copy.deepcopy(SCRIPTED_CFG), "max_step": 0.1},  # several replans
            agent={**copy.deepcopy(FROZEN_AGENT_CFG), "n_taken_env_steps": 1},
        ),
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    lines_after_each_replan = []
    stream = session._stream_replan

    def spy(episode, sample_idx=None):
        stream(episode, sample_idx)
        lines_after_each_replan.append(len(per_iter.read_text().splitlines()))

    monkeypatch.setattr(session, "_stream_replan", spy)
    session.perform_planning()

    episode = session.episodes[0]
    assert episode.num_replans >= 2
    assert lines_after_each_replan == list(range(1, episode.num_replans + 1))
    records = [json.loads(line) for line in per_iter.read_text().splitlines()]
    assert records == session._episode_records(episode, sample_idx=None)
    entries = [json.loads(line) for line in (tmp_path / "logs.json").read_text().splitlines()]
    curve = [(e["step"], e["mpc/success_rate"]) for e in entries if "mpc/success_rate" in e]
    assert curve == [(rec["step"], rec["success_rate"]) for rec in records]
    assert "final_eval/success_rate" in entries[-1]  # the curve comes first


class RecordingRun:
    """A RunLogger that records its calls in order."""

    def __init__(self):
        self.calls = []

    def log(self, data, /):
        self.calls.append(("log", dict(data)))

    def define_metric(self, name, /, *, step_metric):
        self.calls.append(("define_metric", name, step_metric))


def test_session_success_curve_is_plotted_against_the_replan(env, tmp_path, monkeypatch):
    """Streamed success points land between the planner's own per-iteration
    logs, so wandb's call counter no longer matches the replan number; the
    session defines the curve against the ``step`` it logs, before any point."""
    monkeypatch.chdir(tmp_path)
    random.seed(0)
    run = RecordingRun()
    session = PlanningSession(
        make_cfg(
            task_source="random_state",
            goal_H=4,
            max_replans=4,
            planner={**copy.deepcopy(SCRIPTED_CFG), "max_step": 0.1},  # several replans
            agent={**copy.deepcopy(FROZEN_AGENT_CFG), "n_taken_env_steps": 1},
        ),
        wm=ph.LinearWorldModel(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
        wandb_run=run,
    )
    plan = session.planner.plan

    def logging_plan(*args, **kwargs):  # what GD and CEM log per optimizer step
        for i in range(3):
            session.wandb_run.log({f"{session.planner.logging_prefix}/loss": 0.0, "step": i + 1})
        return plan(*args, **kwargs)

    monkeypatch.setattr(session.planner, "plan", logging_plan)
    session.perform_planning()

    assert run.calls[0] == ("define_metric", "mpc/success_rate", "step")
    logged = [call[1] for call in run.calls if call[0] == "log"]
    at = [i for i, entry in enumerate(logged) if "mpc/success_rate" in entry]
    n_replans = session.episodes[0].num_replans
    assert n_replans >= 2
    assert [logged[i]["step"] for i in at] == list(range(1, n_replans + 1))
    assert (np.diff(at) > 1).all()  # planner logs between the points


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
            env_name="dummy",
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
        env_name="dummy",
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

    # a per-sample run still writes one row per task
    saved = np.load(tmp_path / "episodes.npz")
    assert saved["success"].shape == (N_EVALS,) and saved["success"].all()


class NoisyRecordingEnv(CorruptionWrapper):
    """Fresh salt-and-pepper noise on every frame, remembering every frame its
    ``reset`` emitted."""

    def __init__(self):
        super().__init__(ph.DummyAgentEnv(), corruption="snp5", seed=None)
        self.reset_obs: list[dict[str, np.ndarray]] = []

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
        env_name="dummy",
        frameskip=1,
    )
    session.perform_planning()
    for i, episode in enumerate(session.episodes):
        rows = range(N_EVALS) if not per_sample else [i]
        for row, member in zip(rows, [env.envs[r] for r in rows], strict=True):
            assert isinstance(member, NoisyRecordingEnv)
            first = episode.observed["visual"][row if not per_sample else 0, 0]
            source_render, episode_render = (
                member.reset_obs
            )  # the source's reset, then the episode's
            assert np.array_equal(first, episode_render["visual"])
            assert not np.array_equal(first, source_render["visual"])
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
        env_name="dummy",
        frameskip=1,
    )
    assert isinstance(session.planner, GDPlanner)
    assert session.goal_H == 2


def _bf16_full_gd():
    return {**copy.deepcopy(GD_CFG), "opt_steps": 3, "precision": "bf16-full"}


def _assert_shared_model_fp32(session):
    assert all(p.dtype is torch.float32 for p in session.wm.parameters()), (
        "bf16-full cast the session's model, which reporting and adaptation share"
    )


@pytest.mark.gpu
def test_bf16_full_session_with_reporting_on(env, tmp_path, monkeypatch):
    """Reporting reuses the session's model after planning and feeds it fp32. With
    the full cast applied to that shared model, it crashed before final_eval."""
    if not torch.cuda.is_available():  # pragma: no cover - guarded by the gpu marker
        pytest.skip("needs CUDA")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    session = PlanningSession(
        make_cfg(
            max_replans=2,
            planner=_bf16_full_gd(),
            agent={**copy.deepcopy(FROZEN_AGENT_CFG), "n_taken_env_steps": 1},
            n_plot_samples=1,
            save_latents=True,
        ),
        wm=ph.make_tiny_world_model().cuda(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    assert session.planner._full_bf16
    logs = session.perform_planning()
    assert "final_eval/success_rate" in logs
    _assert_shared_model_fp32(session)


@pytest.mark.gpu
def test_bf16_full_session_with_adaptation(env, tmp_path, monkeypatch):
    """Adaptation trains the session's model between replans. It must run on fp32
    weights, and each plan must use the weights adaptation left behind."""
    if not torch.cuda.is_available():  # pragma: no cover - guarded by the gpu marker
        pytest.skip("needs CUDA")
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    random.seed(0)
    session = PlanningSession(
        make_cfg(
            max_replans=3,
            planner={**_bf16_full_gd(), "horizon_env_steps": 2},
            agent={
                "name": "adajepa",
                "n_taken_env_steps": 1,
                "per_sample": True,
                "reuse_actions": True,
                "adapt": {"lr": 1e-3, "steps": 1, "replay_buffer": "recent2"},
            },
        ),
        wm=ph.make_tiny_world_model().cuda(),
        dset=ph.DummyDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    planner = session.planner
    assert planner._full_bf16 and session.adaptation is not None

    # after every refresh the copy must equal the shared model's CURRENT weights
    shared = [p for _, p in sorted(session.wm.named_parameters())]
    seen = []
    refresh = planner._refresh_full_cast

    def checked_refresh():
        refresh()
        copied = [p for _, p in sorted(planner.wm.named_parameters())]
        assert all(
            torch.equal(c, s.to(torch.bfloat16)) for c, s in zip(copied, shared, strict=True)
        )
        seen.append([s.detach().clone() for s in shared])

    monkeypatch.setattr(planner, "_refresh_full_cast", checked_refresh)
    logs = session.perform_planning()

    assert "final_eval/success_rate" in logs
    _assert_shared_model_fp32(session)
    assert len(seen) >= 2, "fewer than two plans, so no adaptation happened between them"
    assert any(not torch.equal(a, b) for a, b in zip(seen[0], seen[1], strict=True)), (
        "the shared model did not change between plans, so the refresh went untested"
    )


def test_final_pose_medians_pool_samples_across_episodes():
    from jepa_agent.agents.base import TextGoal
    from jepa_agent.agents.episode import BatchEpisode
    from jepa_agent.planning.tasks import TaskSpec

    def episode(values):
        env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in values])
        initial = np.zeros((len(values), 2))
        obs, _ = env.reset(list(range(len(values))), initial)
        obs = {key: val[:, None] for key, val in obs.items()}  # (B, T=1, ...)
        result = BatchEpisode(
            env,
            obs,
            ph.make_action_spec(),
            tasks=initial + 100,
            budget_replans=1,
            n_taken_fs_actions=1,
        )
        result.step(torch.zeros(len(values), 1, 2))
        result.metrics["heading_error"] = np.array(values)[:, None]
        result.metrics["strict_position_success"] = (np.array(values) > 0)[:, None]
        env.close()
        return result

    session = object.__new__(PlanningSession)
    session.task_spec = TaskSpec(
        env_name="dummy",
        state_0=np.zeros((3, 2)),
        params=[{}, {}, {}],
        state_g=None,
        goal=TextGoal("unused"),
        goal_H=1,
        gt_actions=None,
    )
    session.n_plot_samples = 0
    logs = session._final_report([episode([0.0]), episode([1.0]), episode([3.0])])
    batched = session._final_report([episode([0.0, 1.0, 3.0])])
    assert logs["median_heading_error"] == batched["median_heading_error"] == 1.0
    assert logs["mean_heading_error"] == pytest.approx(4 / 3)
    assert logs["median_strict_position_success"] == batched["median_strict_position_success"] == 1
    assert logs["mean_strict_position_success"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("low", [0, -1])
def test_session_defaults_planner_bounds_to_the_manifest(env, tmp_path, monkeypatch, low):
    monkeypatch.chdir(tmp_path)

    class ManifestDset(ph.DummyDset):
        manifest: ClassVar[dict] = {"view": "egocentric"}
        action_low = np.array([low, -1.0])
        action_high = np.ones(2)

    monkeypatch.setattr(
        "jepa_agent.envs.pointmaze.manifest.validate_environment", lambda manifest, env: None
    )
    monkeypatch.setattr(ph.DummyAgentEnv, "env", None, raising=False)
    session = PlanningSession(
        make_cfg(),
        wm=ph.LinearWorldModel(),
        dset=ManifestDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    low_t, high_t = session.planner.action_bounds
    assert torch.equal(low_t, torch.tensor([float(low), -1.0]))
    assert torch.equal(high_t, torch.ones(2))


def test_session_ignores_other_collection_manifests(env, tmp_path, monkeypatch):
    """A DMC-style manifest (no egocentric view) neither validates a maze nor bounds the planner."""
    monkeypatch.chdir(tmp_path)

    class OtherDset(ph.DummyDset):
        manifest: ClassVar[dict] = {"task": "reacher"}
        action_low = np.array([-1.0, -1.0])
        action_high = np.ones(2)

    session = PlanningSession(
        make_cfg(),
        wm=ph.LinearWorldModel(),
        dset=OtherDset(traj_len=8),
        env=env,
        env_name="dummy",
        frameskip=1,
    )
    assert session.planner.action_bounds is None


@pytest.mark.parametrize("explicit", [False, True])
def test_action_bounds_are_explicit_session_config(env, tmp_path, monkeypatch, explicit):
    monkeypatch.chdir(tmp_path)

    class BoundedDset(ph.DummyDset):
        action_low = (-0.2, -0.1)
        action_high = (0.3, 0.4)

    dset = BoundedDset(traj_len=8)
    cfg = make_cfg(
        raw_action_low=dset.action_low if explicit else None,
        raw_action_high=dset.action_high if explicit else None,
    )
    session = PlanningSession(cfg, ph.LinearWorldModel(), dset, env, "dummy", frameskip=1)
    if explicit:
        low, high = session.planner.action_bounds
        assert torch.equal(low, torch.tensor(dset.action_low))
        assert torch.equal(high, torch.tensor(dset.action_high))
    else:
        assert session.planner.action_bounds is None


@pytest.mark.env
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("mismatch", [False, True])
def test_session_validates_real_pointmaze_manifest(tmp_path, monkeypatch, wrapped, mismatch):
    pytest.importorskip("mujoco")
    from jepa_agent.agents.base import TextGoal
    from jepa_agent.envs.pointmaze.manifest import CONTRACT_KEYS
    from jepa_agent.envs.pointmaze.wrapper import PointMazeAgentEnv
    from jepa_agent.planning.tasks import TaskSpec

    monkeypatch.chdir(tmp_path)
    member = PointMazeAgentEnv(view="egocentric", maze_scale=2)
    sim = member.env
    manifest = {key: getattr(sim, key) for key in CONTRACT_KEYS}
    manifest.update(
        action_low=sim.action_low.tolist(),
        action_high=sim.action_high.tolist(),
        maze="u_maze",
        physics_steps_per_env_step=sim.frame_skip,
        physics_timestep=sim.model.opt.timestep,
    )
    if mismatch:
        manifest["agent_radius"] = sim.agent_radius + 0.1

    class ManifestDset(ph.DummyDset):
        manifest: dict
        action_low: np.ndarray
        action_high: np.ndarray

    dset = ManifestDset(traj_len=8)
    dset.manifest = manifest
    dset.action_low, dset.action_high = sim.action_low, sim.action_high
    vector = SyncVectorAgentEnv([lambda: CorruptionWrapper(member, "dark") if wrapped else member])

    # Keep this wiring test headless; manifest validation uses the real simulator.
    def tasks(source, ctx):
        assert ctx.min_goal_distance == 0.0  # explicit null coalesces to zero
        return TaskSpec(
            env_name="point_maze",
            state_0=np.zeros((1, 7)),
            params=[{}],
            state_g=None,
            goal=TextGoal("unused"),
            goal_H=3,
            gt_actions=None,
        )

    monkeypatch.setattr("jepa_agent.planning.session.prepare_task_spec", tasks)
    try:
        if mismatch:
            with pytest.raises(ValueError, match="agent_radius"):
                PlanningSession(
                    make_cfg(n_evals=1, min_goal_distance=None),
                    ph.LinearWorldModel(),
                    dset,
                    vector,
                    "point_maze",
                    1,
                )
        else:
            session = PlanningSession(
                make_cfg(n_evals=1, min_goal_distance=None),
                ph.LinearWorldModel(),
                dset,
                vector,
                "point_maze",
                1,
            )
            assert session.task_spec.env_name == "point_maze"
    finally:
        vector.close()
