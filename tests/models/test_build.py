"""`build_jepa_wm` applies the train_* flags: requires_grad is decided before composition."""

import pytest

torch = pytest.importorskip("torch")

from training_helpers import smoke_train_cfg  # noqa: E402

from jepa_agent.models.build import build_jepa_wm  # noqa: E402


def trainable(module):
    return [p.requires_grad for p in module.parameters()]


def build(*overrides):
    return build_jepa_wm(smoke_train_cfg(*overrides).model, action_dim=2, proprio_dim=2)


def test_train_encoder_freezes_the_visual_encoder_only():
    wm = build("model.train_encoder=false")
    assert not any(trainable(wm.encoder.visual))
    assert all(trainable(wm.encoder.proprio))  # follows the action flag
    assert all(trainable(wm.action_encoder)) and all(trainable(wm.predictor))


def test_train_action_encoder_freezes_both_tokenizers():
    wm = build("model.train_action_encoder=false")
    assert not any(trainable(wm.action_encoder))
    assert not any(trainable(wm.encoder.proprio))
    assert all(trainable(wm.encoder.visual))


def test_train_predictor_freezes_the_predictor():
    wm = build("model.train_predictor=false")
    assert not any(trainable(wm.predictor))
    assert all(trainable(wm.encoder))
