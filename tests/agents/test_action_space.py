"""ActionSpaceSpec: the model <-> env action conversions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.agents.action_space import ActionSpaceSpec  # noqa: E402


def make_action_spec():
    return ActionSpaceSpec(
        frameskip=2,
        env_action_dim=2,
        action_mean=np.array([0.5, -1.0], dtype=np.float32),
        action_std=np.array([2.0, 4.0], dtype=np.float32),
    )


def test_round_trip_and_layout():
    action_spec = make_action_spec()
    assert action_spec.action_dim == 4
    fs = torch.randn(3, 4, 4)
    env = action_spec.to_env(fs)
    assert env.shape == (3, 8, 2)
    # first env action of fs action 0 = denormalized first half of its vector
    expected = fs[0, 0, :2] * torch.tensor([2.0, 4.0]) + torch.tensor([0.5, -1.0])
    assert np.allclose(env[0, 0], expected.numpy(), atol=1e-6)
    assert torch.allclose(action_spec.to_fs(env), fs, atol=1e-6)


def test_count_conversion_is_exact():
    action_spec = make_action_spec()
    assert action_spec.to_fs_count(6) == 3
    with pytest.raises(ValueError, match="not divisible"):
        action_spec.to_fs_count(5)


def test_normalized_bounds_are_tiled_in_raw_column_order():
    spec = ActionSpaceSpec(
        frameskip=3,
        env_action_dim=2,
        action_mean=np.array([0.5, 0]),
        action_std=np.array([0.5, 2]),
        action_low=np.array([0, -1]),
        action_high=np.array([1, 1]),
    )
    projected = spec.project(torch.tensor([[[-10.0, 10.0, 10.0, -10.0, -10.0, 10.0]]]))
    torch.testing.assert_close(projected, torch.tensor([[[-1.0, 0.5, 1.0, -0.5, -1.0, 0.5]]]))
    np.testing.assert_array_equal(spec.to_env(projected), [[[0, 1], [1, -1], [0, 1]]])
