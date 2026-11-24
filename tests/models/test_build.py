"""`build_jepa_wm` applies the train_* flags (requires_grad is decided before
composition) and refuses the removed proprio repeat."""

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


def test_a_proprio_repeat_other_than_one_is_refused():
    """Configs saved before the repeat was removed carry num_proprio_repeat: 1 loads, any
    other value is refused instead of building a narrower model."""
    assert build("+model.num_proprio_repeat=1").encoder.part_names == ("visual", "proprio")
    with pytest.raises(ValueError, match="num_proprio_repeat=2"):
        build("+model.num_proprio_repeat=2")
