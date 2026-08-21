import pytest

torch = pytest.importorskip("torch")

from hydra import compose, initialize_config_module  # noqa: E402

from jepa_agent.models import build_world_model  # noqa: E402
from jepa_agent.models.checkpoint import (  # noqa: E402
    load_checkpoint,
    load_world_model,
    save_checkpoint,
)

ACTION_DIM, PROPRIO_DIM = 2, 7

# dummy encoder + no decoder avoids network access (torch.hub / weight downloads)
OVERRIDES = [
    "+model=world_model",
    "model/encoder=dummy",
    "model/decoder=none",
    "model.image_size=32",
    "+model/regularizer@model.regularizers.vicreg=vicreg",
]


@pytest.fixture(scope="module")
def cfg():
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        return compose(config_name="config", overrides=OVERRIDES)


def test_build_world_model_from_config(cfg):
    model = build_world_model(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    assert model.predictor is not None
    assert model.decoder is None
    assert set(model.regularizers) == {"vicreg"}
    # dummy encoder: single token; feature concat keeps 1 token
    assert model.conditioner.num_tokens(1) == 1


def test_checkpoint_round_trip(cfg, tmp_path):
    model = build_world_model(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    assert model.predictor is not None
    optimizers = {"predictor": torch.optim.AdamW(model.predictor.parameters(), lr=1e-3)}
    path = tmp_path / "ckpt" / "model.pt"
    save_checkpoint(
        path,
        model,
        config=cfg.model,
        action_dim=ACTION_DIM,
        proprio_dim=PROPRIO_DIM,
        optimizers=optimizers,
        meta={"epoch": 3},
    )

    reloaded, ckpt = load_world_model(path)
    assert ckpt.meta["epoch"] == 3
    assert ckpt.action_dim == ACTION_DIM
    assert ckpt.optim_state_dicts is not None and "predictor" in ckpt.optim_state_dicts
    for (k1, p1), (k2, p2) in zip(
        model.state_dict().items(), reloaded.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)


def test_load_checkpoint_rejects_unknown_version(cfg, tmp_path):
    model = build_world_model(cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, config=cfg.model, action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM)
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = 99
    torch.save(payload, path)
    with pytest.raises(ValueError, match="format_version"):
        load_checkpoint(path)
