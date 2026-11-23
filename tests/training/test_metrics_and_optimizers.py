import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")


import training_helpers as th  # noqa: E402

from jepa_agent.logging import MetricAccumulator, NullRun, init_wandb  # noqa: E402
from jepa_agent.models import (  # noqa: E402
    ConcatEncoder,
    Decoder,
    Encoder,
    JEPAWorldModel,
    Modality,
    ProprioceptiveEmbedding,
)
from jepa_agent.models.objectives import Loss, Objective, PredMSE, ReconMSE  # noqa: E402
from jepa_agent.models.predictors.vit import ViTPredictor  # noqa: E402
from jepa_agent.training.train_jepa_wm import build_optimizers  # noqa: E402

TRAINING_CFG = OmegaConf.create(
    {
        "optimizers": {
            "encoder": {"modules": ["encoder.visual"], "optimizer": "Adam", "lr": 1e-5},
            "proprio_encoder": {"modules": ["encoder.proprio"], "optimizer": "AdamW", "lr": 5e-4},
            "action_encoder": {"modules": ["action_encoder"], "optimizer": "AdamW", "lr": 5e-4},
            "predictor": {"modules": ["predictor"], "optimizer": "AdamW", "lr": 5e-4},
            "decoder": {"modules": ["heads.decoder"], "optimizer": "Adam", "lr": 3e-4},
        },
    }
)


def make_wm(decoder=True, proprio=True, decoder_trainable=True):
    parts: dict[str, Encoder] = {"visual": th.SmokeEncoder()}
    if proprio:
        parts["proprio"] = ProprioceptiveEmbedding(in_chans=2, emb_dim=3, modality=Modality.PROPRIO)
    encoder = ConcatEncoder(parts, fusion="broadcast")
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


def params_of(opt):
    return {id(p) for g in opt.param_groups for p in g["params"]}


def test_build_optimizers_full_model():
    wm = make_wm()
    opts = build_optimizers(wm, TRAINING_CFG)
    assert set(opts) == {"encoder", "proprio_encoder", "action_encoder", "predictor", "decoder"}
    assert isinstance(opts["encoder"], torch.optim.Adam)
    assert isinstance(opts["predictor"], torch.optim.AdamW)
    assert opts["encoder"].param_groups[0]["lr"] == pytest.approx(1e-5)
    assert opts["decoder"].param_groups[0]["lr"] == pytest.approx(3e-4)
    assert params_of(opts["encoder"]) == {id(p) for p in wm.encoder.visual.parameters()}
    assert params_of(opts["proprio_encoder"]) == {id(p) for p in wm.encoder.proprio.parameters()}
    assert params_of(opts["action_encoder"]) == {id(p) for p in wm.action_encoder.parameters()}


def test_build_optimizers_skips_absent_modules_and_frozen_heads():
    assert "decoder" not in build_optimizers(make_wm(decoder=False), TRAINING_CFG)
    assert "proprio_encoder" not in build_optimizers(make_wm(proprio=False), TRAINING_CFG)
    assert "decoder" not in build_optimizers(make_wm(decoder_trainable=False), TRAINING_CFG)


def test_build_optimizers_every_trainable_parameter_lands_in_one_group():
    wm = make_wm()
    missing_predictor = OmegaConf.create(TRAINING_CFG)
    del missing_predictor.optimizers["predictor"]
    with pytest.raises(ValueError, match=r"no optimizer group.*predictor"):
        build_optimizers(wm, missing_predictor)

    twice = OmegaConf.create(TRAINING_CFG)
    twice.optimizers["also_predictor"] = {"modules": ["predictor"], "optimizer": "Adam", "lr": 1e-3}
    with pytest.raises(ValueError, match=r"groups 'predictor' and 'also_predictor'"):
        build_optimizers(wm, twice)

    typo = OmegaConf.create(TRAINING_CFG)
    typo.optimizers["predictor"]["modules"] = ["predictr"]  # resolves to nothing, then uncovered
    with pytest.raises(ValueError, match=r"no optimizer group"):
        build_optimizers(wm, typo)

    no_head_group = OmegaConf.create(TRAINING_CFG)
    del no_head_group.optimizers["decoder"]  # a head nobody assigned a group
    with pytest.raises(ValueError, match=r"no optimizer group.*heads\.decoder"):
        build_optimizers(wm, no_head_group)
