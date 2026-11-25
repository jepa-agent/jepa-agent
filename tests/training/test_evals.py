from typing import cast

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models.base import WorldModel  # noqa: E402
from jepa_agent.training.evals import openloop_rollout, plot_imgs, plot_samples  # noqa: E402


class _TrajectoryDataset:
    def __init__(self, observations: int) -> None:
        self.observations = observations

    def __len__(self) -> int:
        return 1

    def __getitem__(self, _index: int):
        visual = torch.arange(self.observations, dtype=torch.float32).reshape(
            self.observations, 1, 1, 1
        )
        actions = torch.zeros(self.observations - 1, 1)
        return {"visual": visual}, actions, torch.zeros(self.observations, 1), {}


class _Encoder:
    @staticmethod
    def split(z):
        return {"visual": z}


class _RolloutModel:
    def __init__(self) -> None:
        self.encoder = _Encoder()
        self.heads: dict[str, object] = {}

    @staticmethod
    def encode(obs):
        return obs["visual"]

    @staticmethod
    def rollout(obs, actions):
        final_context = obs["visual"][:, -1:]
        return final_context.repeat(1, actions.shape[1], 1, 1, 1)


@pytest.mark.parametrize("observations, frameskip", [(26, 5), (21, 1)])
def test_openloop_rollout_accepts_exact_minimum_length(observations, frameskip) -> None:
    metrics = openloop_rollout(
        cast(WorldModel, _RolloutModel()),
        _TrajectoryDataset(observations=observations),
        frameskip=frameskip,
        num_hist=3,
        seed=0,
        device="cpu",
        num_rollout=1,
    )

    assert set(metrics) == {"z_visual_err_rollout", "z_visual_err_rollout_1framestart"}


def test_openloop_rollout_rejects_short_dataset() -> None:
    with pytest.raises(ValueError, match="26 observations"):
        openloop_rollout(
            cast(WorldModel, _RolloutModel()),
            _TrajectoryDataset(observations=25),
            frameskip=5,
            num_hist=3,
            seed=0,
            device="cpu",
            num_rollout=1,
        )


def test_plots_lay_camera_views_side_by_side(tmp_path) -> None:
    """Two views stacked on the channel axis plot as one RGB frame twice as wide; save_image
    pads every cell by 2 px."""
    from PIL import Image

    side, wrist = torch.zeros(2, 4, 3, 8, 8), torch.ones(2, 4, 3, 8, 8)
    frames = torch.cat([side, wrist], dim=2)  # (b, t, 6, H, W)
    plot_samples(frames, frames[:, 2:], frames, num_pred=2, out_path=tmp_path / "s.png")
    columns = 2 * 4  # samples x frames; rows: ground truth, prediction, reconstruction
    with Image.open(tmp_path / "s.png") as img:
        assert img.size == (columns * (16 + 2) + 2, 3 * (8 + 2) + 2) and img.mode == "RGB"
    plot_imgs(frames[0], num_columns=4, img_name=tmp_path / "i.png")
    with Image.open(tmp_path / "i.png") as img:
        assert img.size == (4 * (16 + 2) + 2, 8 + 4)
