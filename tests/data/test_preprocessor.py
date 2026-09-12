import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data import Preprocessor, default_transform  # noqa: E402
from jepa_agent.modalities import Modality  # noqa: E402


@pytest.fixture
def preprocessor() -> Preprocessor:
    return Preprocessor(
        action_mean=torch.tensor([1.0, -1.0]),
        action_std=torch.tensor([2.0, 4.0]),
        state_mean=torch.zeros(3),
        state_std=torch.ones(3) * 2,
        proprio_mean=torch.tensor([0.5]),
        proprio_std=torch.tensor([0.25]),
        transform=default_transform(16),
    )


def test_action_normalize_round_trip(preprocessor):
    actions = torch.randn(2, 5, 2)
    normalized = preprocessor.normalize_actions(actions)
    assert torch.allclose(preprocessor.denormalize_actions(normalized), actions, atol=1e-6)


def test_normalize_states(preprocessor):
    states = torch.ones(4, 3)
    assert torch.allclose(preprocessor.normalize_states(states), torch.full((4, 3), 0.5))


def test_transform_obs_shapes_and_scaling(preprocessor):
    obs = {
        Modality.VISUAL: np.full((2, 3, 24, 24, 3), 255, dtype=np.uint8),
        Modality.PROPRIO: np.zeros((2, 3, 1), dtype=np.float32),
    }
    out = preprocessor.transform_obs(obs)
    # channels-first, resized/cropped to 16, and 255 -> 1.0 -> normalized to +1.
    assert out[Modality.VISUAL].shape == (2, 3, 3, 16, 16)
    assert torch.allclose(out[Modality.VISUAL], torch.ones_like(out[Modality.VISUAL]))
    # (0 - 0.5) / 0.25 = -2
    assert torch.allclose(out[Modality.PROPRIO], torch.full((2, 3, 1), -2.0))
