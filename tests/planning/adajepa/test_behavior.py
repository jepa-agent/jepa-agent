"""Behavioral guarantees of the AdaJEPA planning arm, asserted through the real
`AdaJEPAMPCPlanner.plan` flow (not TTA unit calls):

- planners run the world model in eval mode, and adaptation restores eval mode
  before the next replan;
- only the selected (tta_parameters) subset is ever updated;
- weights are reset to the pre-adaptation snapshot at every trajectory boundary
  (per-sample independent adaptation) and once more after planning.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("imageio")
pytest.importorskip("tqdm")
pytest.importorskip("hydra")

import numpy as np  # noqa: E402
import planning_helpers as ph  # noqa: E402

from jepa_agent.envs.vector import SyncVectorAgentEnv  # noqa: E402
from jepa_agent.planning.adajepa.mpc import AdaJEPAMPCPlanner  # noqa: E402
from jepa_agent.planning.evaluator import PlanEvaluator  # noqa: E402

N_ITERS = 2  # both trajectories need two replans (distance 1.2, max_step 0.6)


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(0)
    init_states = np.array([[0.0, 0.0], [0.0, 0.5]])
    goal_states = init_states + np.array([[1.2, 0.0], [1.2, 0.0]])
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
        adapt={"lr": 1e-2, "steps": 1, "replay_buffer": "recent2"},
        max_iter=N_ITERS,
        n_taken_actions=1,
        sub_planner={
            "_target_": "adajepa_helpers.RecordingScriptedPlanner",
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
    yield planner, wm, obs_0, obs_g
    env.close()


def adapted_snapshot(wm):
    return [p.detach().clone() for p in wm.predictor.tta_parameters(True)] + [
        p.detach().clone() for p in wm.encoder.tta_parameters(True)
    ]


def all_equal(params, snapshot):
    return all(torch.equal(p, s) for p, s in zip(params, snapshot, strict=True))


def test_planner_puts_model_in_eval_mode_and_freezes_it(setup):
    planner, wm, _, _ = setup
    # BasePlanner contract: eval mode, no grads, before any planning happens
    assert not wm.training
    assert not wm.predictor.training and not wm.encoder.training
    assert all(not p.requires_grad for p in wm.parameters())
    assert planner.sub_planner.wm is wm  # sub-planner shares the same frozen model


def test_adaptation_touches_only_selected_params_and_resets_per_trajectory(setup):
    planner, wm, obs_0, obs_g = setup
    snapshot = adapted_snapshot(wm)
    untouched_before = [
        p.detach().clone()
        for module in (wm.action_encoder, wm.proprio_encoder)
        for p in module.parameters()
    ] + [wm.predictor.pos_embedding.detach().clone()]

    planner.plan(obs_0, obs_g)
    records = planner.sub_planner.records
    assert len(records) == 2 * N_ITERS  # two trajectories, two replans each
    assert np.all(planner.is_success)

    # eval mode at every replan: adaptation flips predictor/encoder to train
    # mode internally but must hand back an eval-mode model
    for rec in records:
        assert not rec["model_training"]
        assert not rec["predictor_training"]
        assert not rec["encoder_training"]

    first_a, second_a, first_b, second_b = records

    # trajectory boundaries: each sample starts from the pristine snapshot,
    # with no warm-start leakage from the previous sample
    assert all_equal(first_a["adapted_params"], snapshot[: len(first_a["adapted_params"])])
    assert all_equal(first_b["adapted_params"], snapshot[: len(first_b["adapted_params"])])
    assert not first_a["warm_start"] and not first_b["warm_start"]

    # within a trajectory: adaptation is live (params moved after the first
    # env feedback) and the warm start carries over
    assert not all_equal(second_a["adapted_params"], snapshot[: len(second_a["adapted_params"])])
    assert not all_equal(second_b["adapted_params"], snapshot[: len(second_b["adapted_params"])])
    assert second_a["warm_start"] and second_b["warm_start"]

    # only the selected subset ever moves: tokenizers and the predictor's
    # non-last-layer parameters are bitwise untouched by the whole run
    untouched_after = [
        p for module in (wm.action_encoder, wm.proprio_encoder) for p in module.parameters()
    ] + [wm.predictor.pos_embedding]
    assert all_equal(untouched_after, untouched_before)

    # final reset: the model leaves planning exactly as it entered
    assert all_equal(adapted_snapshot(wm), snapshot)
    assert not wm.training and all(not p.requires_grad for p in wm.parameters())
