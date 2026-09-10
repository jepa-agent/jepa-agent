import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace  # noqa: E402

import training_helpers as th  # noqa: E402

from jepa_agent.models import (  # noqa: E402
    Decoder,
    JEPAWorldModel,
    Modality,
    ProprioceptiveEmbedding,
    VisualProprioEncoder,
)
from jepa_agent.models.objectives import Loss, Objective, PredMSE, ReconMSE  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402
from jepa_agent.planning.planners.base import NullRun  # noqa: E402
from jepa_agent.training.trainer import (  # noqa: E402
    MetricAccumulator,
    build_optimizers,
    init_wandb,
)

TRAINING_CFG = SimpleNamespace(
    encoder_lr=1e-5,
    predictor_lr=5e-4,
    action_encoder_lr=5e-4,
    head_lr={"decoder": 3e-4},
    objective_lr=1e-5,
)


def make_wm(decoder=True, proprio=True, decoder_trainable=True):
    encoder = VisualProprioEncoder(
        visual=th.SmokeEncoder(),
        proprio=ProprioceptiveEmbedding(in_chans=2, emb_dim=3, modality=Modality.PROPRIO)
        if proprio
        else None,
    )
    action_encoder = ProprioceptiveEmbedding(in_chans=2, emb_dim=2, modality=Modality.ACTION)
    predictor = ViTPredictor(
        num_hist=2,
        num_pred=1,
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=2,
        depth=1,
        heads=2,
        mlp_dim=16,
        dim_head=4,
    )
    heads: dict[str, Decoder] = {}
    losses: dict[str, Loss] = {"pred_mse": PredMSE()}
    if decoder:
        heads["decoder"] = th.SmokeDecoder(8, trainable=decoder_trainable)
        losses["recon_mse"] = ReconMSE()
    return JEPAWorldModel(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        heads=heads,
        objective=Objective(losses=losses),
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
    wm = make_wm()
    opts = build_optimizers(wm, TRAINING_CFG)
    assert set(opts) == {"encoder", "predictor", "action_proprio", "decoder"}
    assert isinstance(opts["encoder"], torch.optim.Adam)
    assert isinstance(opts["predictor"], torch.optim.AdamW)
    assert opts["encoder"].param_groups[0]["lr"] == pytest.approx(1e-5)
    assert opts["decoder"].param_groups[0]["lr"] == pytest.approx(3e-4)
    # the visual backbone alone is in the encoder group; proprio trains with the action tokenizer
    encoder_params = {id(p) for g in opts["encoder"].param_groups for p in g["params"]}
    assert encoder_params == {id(p) for p in wm.encoder.visual.parameters()}
    tokenizer_params = {id(p) for g in opts["action_proprio"].param_groups for p in g["params"]}
    assert tokenizer_params == {id(p) for p in wm.action_encoder.parameters()} | {
        id(p) for p in wm.encoder.proprio.parameters()
    }


def test_build_optimizers_component_gating():
    opts = build_optimizers(make_wm(decoder=False), TRAINING_CFG)
    assert set(opts) == {"encoder", "predictor", "action_proprio"}

    # proprio-ablated: the action/proprio optimizer covers only the action tokenizer
    wm = make_wm(proprio=False)
    opts = build_optimizers(wm, TRAINING_CFG)
    n_params = sum(len(g["params"]) for g in opts["action_proprio"].param_groups)
    assert n_params == len(list(wm.action_encoder.parameters()))

    # a frozen head gets no optimizer
    opts = build_optimizers(make_wm(decoder_trainable=False), TRAINING_CFG)
    assert "decoder" not in opts
