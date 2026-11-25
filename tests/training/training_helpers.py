"""Shared dummies for training tests: a 32px conv encoder, a linear decoder,
and a synthetic in-memory trajectory dataset with a hydra-callable loader."""

from collections.abc import Callable
from types import SimpleNamespace

import torch
from torch import nn
from torchvision import transforms

from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
from jepa_agent.data.visual_obs import VisualObs
from jepa_agent.models import Decoder, Encoder, Modality

IMG = 32


def identity_transform(x):
    return x


class SmokeEncoder(Encoder):
    """Conv encoder producing a 2x2 patch grid over 32px frames."""

    def __init__(self, emb_dim: int = 8):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_tokens = 4
        self.conv = nn.Conv2d(3, emb_dim, kernel_size=IMG // 2, stride=IMG // 2)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.conv(x.flatten(0, 1)).flatten(2).transpose(1, 2).unflatten(0, (b, t))


class FakeDinoBackbone(nn.Module):
    """Stands in for the torch.hub DINOv2 model: same attributes and `forward_features`
    contract, one (frozen-in-practice) parameter, no download."""

    num_features = 384
    patch_size = 14

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward_features(self, x):
        b, _, h, w = x.shape
        n = (h // self.patch_size) * (w // self.patch_size)
        tokens = torch.zeros(b, n, self.num_features) + self.weight
        return {"x_norm_patchtokens": tokens, "x_norm_clstoken": tokens[:, 0]}


def stub_dino_hub(monkeypatch):
    """Route `torch.hub.load` to :class:`FakeDinoBackbone` for the duration of a test."""
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDinoBackbone())


class SmokeVectorEncoder(Encoder):
    """Identity over a state vector: one token whose width is the state dim.
    Parameter-free, so it builds offline and the fused width is easy to assert."""

    def __init__(self, emb_dim: int = 7, **kwargs):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_tokens = 1

    def forward(self, x):
        return x.unsqueeze(2)  # (b, t, d) -> (b, t, 1, d)


class SmokeDecoder(Decoder):
    """Linear patch decoder matching SmokeEncoder's 2x2 grid."""

    def __init__(self, emb_dim: int = 8, trainable: bool = True, **kwargs):
        super().__init__(trainable=trainable)
        self.linear = nn.Linear(emb_dim, 3 * IMG * IMG // 4)

    def check_tokens(self, num_tokens: int) -> None:
        if num_tokens != 4:
            raise ValueError(f"SmokeDecoder reads a 2x2 token grid, got {num_tokens} tokens")

    def forward(self, z):
        v = z[Modality.VISUAL]
        b, t = v.shape[:2]
        return self.linear(v).reshape(b, t, 3, IMG, IMG)


class SyntheticTrajDataset(TrajDataset):
    """In-memory trajectories with the (obs, act, state, params) contract and
    the stats attributes planning/goal code reads. ``channels=6`` stacks two
    camera views on the channel axis."""

    #: the checkpoint statistics the loader was handed on resume (None: a fresh run)
    norm_stats_received: dict | None = None

    def __init__(
        self, n_traj: int = 4, traj_len: int = 12, seed: int = 0, data_path=None, channels: int = 3
    ):
        g = torch.Generator().manual_seed(seed)
        self.data_path = data_path  # the root the loader was handed, like real datasets
        self.action_dim = 2
        self.proprio_dim = 2
        self.state_dim = 2
        self.action_mean = torch.zeros(2)
        self.action_std = torch.ones(2)
        self.state_mean = torch.zeros(2)
        self.state_std = torch.ones(2)
        self.proprio_mean = torch.zeros(2)
        self.proprio_std = torch.ones(2)
        self.transform: Callable | None = identity_transform
        self.obses = torch.rand(n_traj, traj_len, channels, IMG, IMG, generator=g)
        self.actions = torch.rand(n_traj, traj_len, 2, generator=g) * 0.2 - 0.1
        self.states = torch.cumsum(self.actions, dim=1)

    def get_seq_length(self, idx: int) -> int:
        return self.obses.shape[1]

    def __len__(self) -> int:
        return self.obses.shape[0]

    def __getitem__(self, idx: int):
        obs = {"visual": self.obses[idx], "proprio": self.states[idx]}
        return obs, self.actions[idx], self.states[idx], {}


def load_synthetic_dataset(
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    n_traj: int = 4,
    traj_len: int = 12,
    data_path: str | None = None,
    window_stride: int = 1,
    channels: int = 3,
    norm_stats=None,
    normalize_action: bool = False,
    stats_from: str = "train",
):
    """Hydra-callable stand-in for a dataset loader (same return contract,
    ``data_path`` and a checkpoint's ``norm_stats`` included — accepted, stored
    on the datasets, and otherwise ignored)."""
    train = SyntheticTrajDataset(n_traj, traj_len, seed=0, data_path=data_path, channels=channels)
    val = SyntheticTrajDataset(2, traj_len, seed=1, data_path=data_path, channels=channels)
    for dset in (train, val):
        dset.norm_stats_received = norm_stats
    num_frames = num_hist + num_pred
    slicers = {
        "train": TrajSlicerDataset(train, num_frames, frameskip, window_stride=window_stride),
        "valid": TrajSlicerDataset(val, num_frames, frameskip, window_stride=window_stride),
    }
    return slicers, {"train": train, "valid": val}


class SyntheticTrajDataset64(SyntheticTrajDataset):
    """64px variant for models whose conv encoders need larger frames."""

    def __init__(self, n_traj: int = 3, traj_len: int = 14, seed: int = 0):
        super().__init__(n_traj=n_traj, traj_len=traj_len, seed=seed)
        g = torch.Generator().manual_seed(seed)
        self.obses = torch.rand(n_traj, traj_len, 3, 64, 64, generator=g)


def load_synthetic_dataset64(
    num_hist: int = 0,
    num_pred: int = 0,
    frameskip: int = 1,
    n_traj: int = 3,
    traj_len: int = 14,
    norm_stats=None,
):
    """Hydra-callable loader over 64px synthetic trajectories."""
    dset = SyntheticTrajDataset64(n_traj=n_traj, traj_len=traj_len)
    dset.norm_stats_received = norm_stats
    num_frames = max(num_hist + num_pred, 1)
    datasets = {
        "train": TrajSlicerDataset(dset, num_frames, frameskip),
        "valid": TrajSlicerDataset(dset, num_frames, frameskip),
    }
    return datasets, {"train": dset, "valid": dset}


class SyntheticFrameDataset(VisualObs, SyntheticTrajDataset):
    """Synthetic trajectories whose frames load like a LeRobot dataset's: stored uint8,
    scaled and transformed on read, or served raw with ``frames_uint8``."""

    def __init__(self, n_traj: int = 4, traj_len: int = 12, seed: int = 0, data_path=None):
        super().__init__(n_traj=n_traj, traj_len=traj_len, seed=seed, data_path=data_path)
        self.raw = (self.obses * 255).to(torch.uint8).permute(0, 1, 3, 4, 2)  # (N, T, H, W, C)
        self.proprios = self.states
        self.readers = [SimpleNamespace(feature_cache=None, frame_cache=None)]
        self.transform = transforms.Normalize(0.5, 0.5)

    def load_raw_frames(self, episode_idx: int, frame_indices) -> torch.Tensor:
        return self.raw[episode_idx, list(frame_indices)]


def load_synthetic_frame_dataset(num_hist: int = 0, num_pred: int = 0, frameskip: int = 1):
    """Hydra-callable loader over :class:`SyntheticFrameDataset`."""
    train, val = SyntheticFrameDataset(seed=0), SyntheticFrameDataset(n_traj=2, seed=1)
    num_frames = num_hist + num_pred
    slicers = {
        "train": TrajSlicerDataset(train, num_frames, frameskip),
        "valid": TrajSlicerDataset(val, num_frames, frameskip),
    }
    return slicers, {"train": train, "valid": val}


def smoke_train_cfg(*overrides):
    """The `train` config on the smoke encoder/decoder, for factory- and trainer-level tests."""
    from hydra import compose, initialize_config_module
    from omegaconf import open_dict

    base = [
        "model.image_size=32",
        "model.predictor.num_hist=2",
        "model.predictor.num_pred=1",
        "model.predictor.depth=1",
        "model.predictor.heads=2",
        "model.predictor.mlp_dim=16",
        "model.action_emb_dim=4",
        "model.proprio_emb_dim=3",
    ]
    with initialize_config_module(config_module="jepa_agent.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[*base, *overrides])
    with open_dict(cfg):
        cfg.model.encoder = {"_target_": "training_helpers.SmokeEncoder"}
        if cfg.model.get("heads") and cfg.model.heads.get("decoder"):
            cfg.model.heads.decoder = {
                "_target_": "training_helpers.SmokeDecoder",
                "trainable": bool(cfg.model.heads.decoder.get("trainable", True)),
            }
    return cfg
