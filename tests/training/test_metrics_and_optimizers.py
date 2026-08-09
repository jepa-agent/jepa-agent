import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace  # noqa: E402

import training_helpers as th  # noqa: E402

from jepa_agent.losses import StopGradTarget  # noqa: E402
from jepa_agent.models import FeatureConcat, WorldModel  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402
from jepa_agent.planning.base import NullRun  # noqa: E402
from jepa_agent.training.metrics_log import MetricAccumulator, init_wandb  # noqa: E402
from jepa_agent.training.optimizers import build_optimizers  # noqa: E402

TRAINING_CFG = SimpleNamespace(
    encoder_lr=1e-5, predictor_lr=5e-4, action_encoder_lr=5e-4, decoder_lr=3e-4
)


def make_wm(predictor=True, decoder=True, proprio=True):
    conditioner = FeatureConcat(proprio_emb_dim=3 if proprio else 0, action_emb_dim=2)
    vit = None
    if predictor:
        vit = ViTPredictor(
            num_patches=conditioner.num_tokens(4),
            num_frames=2,
            dim=conditioner.predictor_dim(8),
            depth=1,
            heads=2,
            mlp_dim=16,
            dim_head=4,
        )
    return WorldModel(
        image_size=th.IMG,
        num_hist=2,
        num_pred=1,
        encoder=th.SmokeEncoder(),
        proprio_encoder=torch.nn.Linear(2, 3) if proprio else None,
        action_encoder=torch.nn.Linear(2, 2),
        predictor=vit,
        decoder=th.SmokeDecoder(8) if decoder else None,
        conditioner=conditioner,
        target=StopGradTarget(),
    )


def test_metric_accumulator_means_and_flush():
    acc = MetricAccumulator()
    acc.update({"loss": [1.0, 3.0], "aux": torch.tensor(2.0)})
    acc.update({"loss": [5.0]})
    means = acc.means()
    assert means["loss"] == pytest.approx(3.0)
    assert means["aux"] == pytest.approx(2.0)
    # means() does not reset
    assert acc.means() == means
    assert acc.flush() == means
    assert acc.flush() == {}


def test_init_wandb_disabled_is_offline_noop():
    run = init_wandb({"wandb": {"mode": "disabled", "project": "x"}})
    assert isinstance(run, NullRun)
    run.log({"a": 1})  # no-op
    run = init_wandb({})  # no wandb node at all
    assert isinstance(run, NullRun)


def test_build_optimizers_full_model():
    opts = build_optimizers(make_wm(), TRAINING_CFG)
    assert set(opts) == {"encoder", "predictor", "action_proprio", "decoder"}
    assert isinstance(opts["encoder"], torch.optim.Adam)
    assert isinstance(opts["predictor"], torch.optim.AdamW)
    assert opts["encoder"].param_groups[0]["lr"] == pytest.approx(1e-5)
    assert opts["decoder"].param_groups[0]["lr"] == pytest.approx(3e-4)


def test_build_optimizers_component_gating():
    opts = build_optimizers(make_wm(predictor=False, decoder=False), TRAINING_CFG)
    assert set(opts) == {"encoder"}

    # proprio-ablated: the action/proprio optimizer covers only the action tokenizer
    wm = make_wm(proprio=False)
    opts = build_optimizers(wm, TRAINING_CFG)
    n_params = sum(len(g["params"]) for g in opts["action_proprio"].param_groups)
    assert n_params == len(list(wm.action_encoder.parameters()))
