"""Meta-World dataset loader tests — sim-free (a synthetic on-disk collection).

Writes a tiny collection in the layout the collector produces, then exercises the
loader: shapes, normalization, lazy per-window decode, random split, and named
manifest splits. No metaworld/MuJoCo needed.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # torch is an optional extra; skip (not error) when absent

from jepa_agent.data.envs.metaworld import (  # noqa: E402
    MetaworldDataset,
    load_metaworld_slice_train_val,
)
from jepa_agent.envs.metaworld.state import OBS_DIM  # noqa: E402

E, TMAX, S, H = (
    4,
    6,
    44,
    8,
)  # episodes, padded len, state dim (obs39+success1+qpos2+qvel2), frame side


def _write_collection(root, splits=None):
    (root / "obses").mkdir(parents=True)
    rng = np.random.default_rng(0)
    seq = [6, 5, 6, 4]
    states = np.zeros((E, TMAX, S), np.float32)
    actions = rng.standard_normal((E, TMAX, 4)).astype(np.float32)
    proprios = rng.standard_normal((E, TMAX, 4)).astype(np.float32)
    for i, ln in enumerate(seq):
        states[i, :ln] = rng.standard_normal((ln, S)).astype(np.float32)
        frames = (rng.integers(0, 256, (ln, H, H, 3))).astype(np.uint8)
        torch.save(torch.from_numpy(frames), root / "obses" / f"episode_{i:03d}.pth")
    torch.save(torch.from_numpy(states), root / "states.pth")
    torch.save(torch.from_numpy(actions), root / "actions.pth")
    torch.save(torch.from_numpy(proprios), root / "proprios.pth")
    torch.save(torch.tensor(seq, dtype=torch.long), root / "seq_lengths.pth")
    manifest = {
        "env_name": "metaworld_drawer_open",
        "conventions": {"action": "outgoing", "action_dim": 4, "state_dim": S, "obs_dim": OBS_DIM},
        "n_episodes": E,
        "episode_success": [1, 0, 1, 0],
    }
    if splits is not None:
        manifest["episode_split"] = splits
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_dataset_shapes_and_normalization(tmp_path):
    _write_collection(tmp_path)
    dset = MetaworldDataset("metaworld_drawer_open", str(tmp_path), transform=None)
    assert len(dset) == E
    assert dset.action_dim == 4 and dset.proprio_dim == 4 and dset.state_dim == S
    assert isinstance(dset.get_seq_length(0), int)  # cast (was a torch scalar in the old loader)
    obs, act, state, _ = dset.get_frames(0, range(dset.get_seq_length(0)))
    assert obs["visual"].shape == (6, 3, H, H)  # (T, C, H, W), lazily decoded
    assert obs["proprio"].shape == (6, 4)
    assert act.shape == (6, 4) and state.shape == (6, S)
    # actions are normalized over unpadded frames -> ~zero mean / unit std
    alla = dset.get_all_actions()
    assert torch.allclose(alla.mean(0), torch.zeros(4), atol=0.4)


def test_random_split_windows(tmp_path):
    _write_collection(tmp_path)
    datasets, _ = load_metaworld_slice_train_val(
        transform=None,
        env_name="metaworld_drawer_open",
        data_path=str(tmp_path),
        num_hist=2,
        num_pred=1,
        frameskip=1,
        split_ratio=0.75,
    )
    assert len(datasets["train"]) > 0 and len(datasets["valid"]) > 0
    obs, act, _ = datasets["train"][0]
    assert obs["visual"].shape[0] == 3 and act.shape[0] == 3  # num_hist + num_pred window


def test_named_manifest_splits(tmp_path):
    _write_collection(tmp_path, splits=["train", "train", "train", "val"])
    _, traj = load_metaworld_slice_train_val(
        transform=None,
        env_name="metaworld_drawer_open",
        data_path=str(tmp_path),
        num_hist=2,
        num_pred=1,
        frameskip=1,
        train_splits=["train"],
        val_splits=["val"],
    )
    assert len(traj["train"]) == 3 and len(traj["valid"]) == 1
