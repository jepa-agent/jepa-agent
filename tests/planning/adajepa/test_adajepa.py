import json
from types import SimpleNamespace
from typing import cast

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402
from jepa_agent.planning.adajepa.mpc import AdaJEPAMPCPlanner  # noqa: E402
from jepa_agent.planning.adajepa.tta import AdaJEPATrainer  # noqa: E402
from jepa_agent.planning.evaluator import PlanEvaluator  # noqa: E402

T = 3  # actions per segment


def make_segment(seed=0, t=T, batch=1):
    g = torch.Generator().manual_seed(seed)
    obs = {
        "visual": torch.rand(batch, t + 1, 3, ph.RENDER, ph.RENDER, generator=g),
        "proprio": torch.rand(batch, t + 1, 2, generator=g),
    }
    act = torch.rand(batch, t, 2, generator=g)
    return obs, act


def adapted_params(trainer):
    return list(trainer._ada_predictor_params) + list(trainer._ada_encoder_params)


def test_finetune_changes_then_reset_restores_bitwise():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=2)
    obs, act = make_segment()

    before = [p.detach().clone() for p in adapted_params(trainer)]
    losses = trainer.finetune([obs], [act])
    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)
    assert any(not torch.equal(p, b) for p, b in zip(adapted_params(trainer), before, strict=True))

    trainer.reset()
    assert all(torch.equal(p, b) for p, b in zip(adapted_params(trainer), before, strict=True))


def test_finetune_touches_only_selected_params():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    predictor = cast(ViTPredictor, wm.predictor)
    proprio_encoder, action_encoder = wm.proprio_encoder, wm.action_encoder
    assert proprio_encoder is not None
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1)
    pos_before = predictor.pos_embedding.detach().clone()
    proprio_before = [p.detach().clone() for p in proprio_encoder.parameters()]
    action_before = [p.detach().clone() for p in action_encoder.parameters()]

    obs, act = make_segment()
    trainer.finetune([obs], [act])

    assert torch.equal(predictor.pos_embedding, pos_before)
    assert all(
        torch.equal(p, b) for p, b in zip(proprio_encoder.parameters(), proprio_before, strict=True)
    )
    assert all(
        torch.equal(p, b) for p, b in zip(action_encoder.parameters(), action_before, strict=True)
    )
    # everything re-frozen after adaptation
    assert all(not p.requires_grad for p in predictor.parameters())
    assert all(not p.requires_grad for p in wm.encoder.parameters())


def test_frozen_encoder_stays_frozen():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1, finetune_encoder=False)
    enc_before = [p.detach().clone() for p in wm.encoder.parameters()]
    obs, act = make_segment()
    trainer.finetune([obs], [act])
    assert all(torch.equal(p, b) for p, b in zip(wm.encoder.parameters(), enc_before, strict=True))


def test_merge_segments_drops_duplicate_boundary_frame():
    obs1, act1 = make_segment(seed=0, t=2)
    obs2, act2 = make_segment(seed=1, t=2)
    # make segment 2 start where segment 1 ends (contiguous)
    for k in obs2:
        obs2[k][:, 0] = obs1[k][:, -1]

    merged_obs, merged_act = AdaJEPATrainer._merge_segments([obs1, obs2], [act1, act2])
    assert len(merged_obs) == 1 and len(merged_act) == 1
    obs, act = merged_obs[0], merged_act[0]
    assert obs["visual"].shape[1] == 5  # 3 + 3 - 1 duplicate
    assert act.shape[1] == 4
    assert torch.equal(obs["visual"][:, :3], obs1["visual"])
    assert torch.equal(obs["visual"][:, 3:], obs2["visual"][:, 1:])
    assert torch.equal(act, torch.cat([act1, act2], dim=1))


def test_score_segments():
    torch.manual_seed(0)
    wm = ph.make_tiny_world_model()
    trainer = AdaJEPATrainer(wm, lr=1e-2, steps=1)
    obs1, act1 = make_segment(seed=0)
    obs2, act2 = make_segment(seed=1)
    scores = trainer.score_segments([obs1, obs2], [act1, act2])
    assert len(scores) == 2
    assert all(isinstance(s, float) and np.isfinite(s) for s in scores)


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [(False, (None, 0)), ("recent3", ("recent", 3)), ("hard10", ("hard", 10))],
)
def test_parse_replay_buffer(cfg, expected):
    assert AdaJEPAMPCPlanner._parse_replay_buffer(cfg) == expected


def test_parse_replay_buffer_invalid():
    with pytest.raises(ValueError, match="replay_buffer"):
        AdaJEPAMPCPlanner._parse_replay_buffer("newest5")


def test_trim_buffer_recent():
    ns = cast(AdaJEPAMPCPlanner, SimpleNamespace(replay_mode="recent", replay_size=2))
    obs, act, scores = list("abcd"), list("ABCD"), [1.0, 2.0, 3.0]
    scores = AdaJEPAMPCPlanner._trim_buffer(ns, obs, act, scores)
    assert obs == ["c", "d"] and act == ["C", "D"]
    assert scores == [2.0, 3.0]


def test_trim_buffer_hard_keeps_top_scores_and_unscored():
    ns = cast(AdaJEPAMPCPlanner, SimpleNamespace(replay_mode="hard", replay_size=2))
    # segment 'd' is newest and unscored -> treated as inf, always kept
    obs, act, scores = list("abcd"), list("ABCD"), [5.0, 1.0, 3.0]
    scores = AdaJEPAMPCPlanner._trim_buffer(ns, obs, act, scores)
    assert obs == ["a", "d"] and act == ["A", "D"]
    assert scores == [5.0, float("inf")]


def test_adajepa_mpc_end_to_end(tmp_path):
    """Per-sample MPC with adaptation: weights adapt during each sample's loop
    and are restored afterwards; per-iteration records land on disk."""
    torch.manual_seed(0)
    init_states = np.array([[0.7, 0.0], [0.0, 0.0]])
    goal_states = np.array([[1.0, 0.0], [1.2, 0.0]])
    n = len(init_states)
    env = SyncVectorAgentEnv([ph.DummyAgentEnv for _ in range(n)])
    seeds = list(range(n))
    obs_0_flat, state_0 = env.prepare(seeds, init_states)
    obs_g_flat, state_g = env.prepare(seeds, goal_states)
    obs_0 = {k: np.expand_dims(v, 1) for k, v in obs_0_flat.items()}
    obs_g = {k: np.expand_dims(v, 1) for k, v in obs_g_flat.items()}

    wm = ph.make_tiny_world_model()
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
    planner = AdaJEPAMPCPlanner(
        adapt={"lr": 1e-3, "steps": 1, "replay_buffer": "recent2"},
        max_iter=2,
        n_taken_actions=1,
        sub_planner={
            "_target_": "planning_helpers.ScriptedSubPlanner",
            "horizon": 2,
            "max_step": 0.6,
        },
        wm=wm,
        env=env,
        action_dim=2,
        objective_fn=None,
        preprocessor=preprocessor,
        evaluator=evaluator,
        wandb_run=None,
        log_filename=str(tmp_path / "logs.json"),
    )
    snapshot = [p.detach().clone() for p in adapted_params(planner.adajepa_trainer)]

    actions, action_len = planner.plan(obs_0, obs_g)

    # per-sample results padded to a common length
    assert actions.shape == (2, 2, 2)
    assert np.array_equal(action_len, [1.0, 2.0])
    assert torch.all(actions[0, 1] == 0)  # sample 0 finished after 1 action -> padded

    # weights restored after planning (final reset)
    assert all(
        torch.equal(p, s)
        for p, s in zip(adapted_params(planner.adajepa_trainer), snapshot, strict=True)
    )

    # evaluator fully restored after the per-sample state swaps
    assert planner.evaluator.env is env
    assert planner.evaluator.seed == seeds
    assert np.array_equal(planner.evaluator.state_g, state_g)

    # adaptation records on disk
    records = [
        json.loads(line) for line in (tmp_path / "per_iter_logs.json").read_text().splitlines()
    ]
    assert len(records) == 3  # 1 iter for sample 0 + 2 iters for sample 1
    assert all("adajepa/pred_loss" in rec for rec in records)
    csv_lines = (tmp_path / "adajepa_losses.csv").read_text().splitlines()
    assert csv_lines[0] == "sample_idx,mpc_iter,adajepa_step,loss"
    assert len(csv_lines) == 4  # header + one adaptation step per iteration
