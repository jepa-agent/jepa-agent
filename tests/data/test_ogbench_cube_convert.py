"""ogbench_cube_convert over a synthetic LeWM-layout HDF5 file."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")
pytest.importorskip("hdf5plugin")

from jepa_agent.data.envs.ogbench import OGBenchDataset  # noqa: E402
from jepa_agent.data.envs.ogbench_cube_convert import (  # noqa: E402
    PROPRIO_H5_KEYS,
    convert,
    split_episodes,
)

E, T, H = 5, 6, 16
PROPRIO_WIDTHS = (3, 1, 1, 1, 1, 6, 6)


def write_h5(path, seed=0):
    rng = np.random.default_rng(seed)
    n = E * T
    with h5py.File(path, "w") as f:
        f["ep_offset"] = np.arange(E, dtype=np.int64) * T
        f["ep_len"] = np.full(E, T, dtype=np.int32)
        f["qpos"] = rng.normal(size=(n, 21))
        f["qvel"] = rng.normal(size=(n, 20))
        action = rng.uniform(-1, 1, (n, 5)).astype(np.float32)
        action[T - 1 :: T] = np.nan  # no action leaves an episode's last frame
        f["action"] = action
        f["reward"] = rng.uniform(size=n)
        for key, width in zip(PROPRIO_H5_KEYS, PROPRIO_WIDTHS, strict=True):
            f[key] = rng.normal(size=(n, width))
        pixels = rng.integers(0, 255, (n, H, H, 3), dtype=np.uint8)
        pixels[:, 0, 0, 0] = np.arange(n) % 256  # frame id stamp
        f["pixels"] = pixels
        return action, pixels


def test_split_episodes_is_a_fixed_partition():
    train, val = split_episodes(10, 0.2, seed=42)
    assert sorted(train + val) == list(range(10)) and len(val) == 2
    assert split_episodes(10, 0.2, seed=42) == (train, val)
    assert split_episodes(10, 0.0, seed=42) == (list(range(10)), [])


def test_convert_layout_conventions_and_loader(tmp_path):
    action, pixels = write_h5(tmp_path / "cube.h5")
    out = tmp_path / "collection"
    manifest = convert(tmp_path / "cube.h5", out, val_fraction=0.2, split_seed=1)

    index = [(e["split"], e["n_episodes"]) for e in manifest["episode_index_map"]]
    assert index == [("expert", 4), ("val-expert", 1)]
    conv = manifest["conventions"]
    assert conv["action"] == "outgoing" and conv["action_dims_real"] == 5
    assert conv["state_dims_real"] == 41 and conv["proprio_dims_real"] == 19
    assert conv["image"]["size"] == H

    train, _val = split_episodes(E, 0.2, seed=1)
    actions = torch.load(out / "actions.pth", weights_only=True)
    assert actions.shape == (E, T, 5) and not torch.isnan(actions).any()
    e0 = train[0]
    assert torch.equal(actions[0, : T - 1], torch.from_numpy(action[e0 * T : e0 * T + T - 1]))
    assert torch.equal(actions[0, T - 1], torch.zeros(5))
    states = torch.load(out / "states.pth", weights_only=True)
    assert states.shape == (E, T, 41)
    proprio = torch.load(out / "proprio.pth", weights_only=True)
    assert proprio.shape == (E, T, 19)
    frames = torch.load(out / "obses" / "episode_000.pth", weights_only=True)
    assert torch.equal(frames, torch.from_numpy(pixels[e0 * T : e0 * T + T]))

    dset = OGBenchDataset("ogbench_cube_single", str(out))
    assert len(dset) == E and dset.proprio_dim == 19 and dset.action_dim == 5


def test_convert_refuses_nan_inside_an_episode(tmp_path):
    write_h5(tmp_path / "cube.h5")
    with h5py.File(tmp_path / "cube.h5", "r+") as f:
        f["action"][2] = np.nan
    with pytest.raises(ValueError, match="NaN actions inside"):
        convert(tmp_path / "cube.h5", tmp_path / "bad", val_fraction=0.0)
    assert not (tmp_path / "bad" / "states.pth").exists()


def test_convert_refuses_nonempty_out_without_overwrite(tmp_path):
    write_h5(tmp_path / "cube.h5")
    out = tmp_path / "coll"
    convert(tmp_path / "cube.h5", out, val_fraction=0.0)
    with pytest.raises(FileExistsError):
        convert(tmp_path / "cube.h5", out, val_fraction=0.0)
    convert(tmp_path / "cube.h5", out, val_fraction=0.0, overwrite=True)
