"""Shared dummies for training tests: a 32px conv encoder, a linear decoder,
and a synthetic in-memory trajectory dataset with a hydra-callable loader."""

import torch
from torch import nn

from jepa_agent.data.traj_dataset import TrajDataset, TrajSlicerDataset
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


class SmokeDecoder(Decoder):
    """Linear patch decoder matching SmokeEncoder's 2x2 grid."""

    def __init__(self, emb_dim: int = 8, trainable: bool = True, **kwargs):
        super().__init__(trainable=trainable)
        self.linear = nn.Linear(emb_dim, 3 * IMG * IMG // 4)

    def forward(self, z):
        v = z[Modality.VISUAL]
        b, t = v.shape[:2]
        return self.linear(v).reshape(b, t, 3, IMG, IMG)


class SyntheticTrajDataset(TrajDataset):
    """In-memory trajectories with the (obs, act, state, env_info) contract and
    the stats attributes planning/goal code reads."""

    def __init__(self, n_traj: int = 4, traj_len: int = 12, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.action_dim = 2
        self.proprio_dim = 2
        self.state_dim = 2
        self.action_mean = torch.zeros(2)
        self.action_std = torch.ones(2)
        self.state_mean = torch.zeros(2)
        self.state_std = torch.ones(2)
        self.proprio_mean = torch.zeros(2)
        self.proprio_std = torch.ones(2)
        self.transform = identity_transform
        self.obses = torch.rand(n_traj, traj_len, 3, IMG, IMG, generator=g)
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
):
    """Hydra-callable stand-in for a dataset loader (same return contract)."""
    train = SyntheticTrajDataset(n_traj=n_traj, traj_len=traj_len, seed=0)
    val = SyntheticTrajDataset(n_traj=2, traj_len=traj_len, seed=1)
    num_frames = num_hist + num_pred
    slicers = {
        "train": TrajSlicerDataset(train, num_frames, frameskip),
        "valid": TrajSlicerDataset(val, num_frames, frameskip),
    }
    return slicers, {"train": train, "valid": val}
