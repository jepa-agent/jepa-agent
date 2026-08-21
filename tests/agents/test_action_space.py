"""ActionSpaceSpec: the model <-> env action conversions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.agents.action_space import ActionSpaceSpec  # noqa: E402


def make_spec():
    return ActionSpaceSpec(
        frameskip=2,
        env_action_dim=2,
        action_mean=np.array([0.5, -1.0], dtype=np.float32),
        action_std=np.array([2.0, 4.0], dtype=np.float32),
    )


def test_round_trip_and_layout():
    spec = make_spec()
    assert spec.action_dim == 4
    fs = torch.randn(3, 4, 4)
    env = spec.to_env(fs)
    assert env.shape == (3, 8, 2)
    # first env action of fs action 0 = denormalized first half of its vector
    expected = fs[0, 0, :2] * torch.tensor([2.0, 4.0]) + torch.tensor([0.5, -1.0])
    assert np.allclose(env[0, 0], expected.numpy(), atol=1e-6)
    assert torch.allclose(spec.to_fs(env), fs, atol=1e-6)


def test_noop_and_masking():
    spec = make_spec()
    fs = torch.ones(2, 3, 4)
    masked = spec.mask_done(fs, np.array([True, False]))
    assert torch.equal(masked[1], fs[1])  # unmasked rows untouched
    assert torch.allclose(masked[0], spec.fs_noop.expand(3, 4))
    # the masked row runs the env no-op
    assert np.allclose(spec.to_env(masked)[0], np.zeros((6, 2)), atol=1e-6)


def test_count_conversion_is_exact():
    spec = make_spec()
    assert spec.to_fs_count(6) == 3
    with pytest.raises(ValueError, match="not divisible"):
        spec.to_fs_count(5)
