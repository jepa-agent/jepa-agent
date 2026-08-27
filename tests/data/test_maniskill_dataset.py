"""ManiSkillDataset over a synthetic on-disk collection in the TS layout."""

import json

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.maniskill import (  # noqa: E402
    ManiSkillDataset,
    load_maniskill_slice_train_val,
)
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

E, T, H = 6, 8, 16
SPEC = TASKS["maniskill_pushcube"]  # action_dim 4, state_dim 35


def write_collection(root, action_convention="outgoing"):
    torch.manual_seed(0)
    states = torch.zeros(E, T, 128)
    states[:, :, : SPEC.state_dim] = torch.randn(E, T, SPEC.state_dim)
    states[:, :, 27] = 1e-3  # constant goal-height column exercises the std guard
    actions = torch.zeros(E, T, 16)
    actions[:, :, : SPEC.action_dim] = torch.randn(E, T, SPEC.action_dim)
    actions[:, :, SPEC.action_dim :] = 7.0  # live "noise padding" that must be sliced off
    torch.save(states, root / "states.pth")
    torch.save(actions, root / "actions.pth")
    torch.save(torch.full((E,), T, dtype=torch.int64), root / "seq_lengths.pth")
    torch.save(torch.zeros(E, T, 1), root / "proprio.pth")
    (root / "obses").mkdir()
    for i in range(E):
        frames = torch.randint(0, 255, (T, H, H, 3), dtype=torch.uint8)
        torch.save(frames, root / "obses" / f"episode_{i:03d}.pth")
    manifest = {
        "conventions": {
            "action": action_convention,
            "action_dims_on_disk": 16,
            "action_dims_real": SPEC.action_dim,
            "state_dims_on_disk": 128,
        },
        "episode_index_map": [
            {"split": "mixed-large", "n_episodes": 4, "global_range": [0, 3]},
            {"split": "val", "n_episodes": 2, "global_range": [4, 5]},
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def collection(tmp_path):
    write_collection(tmp_path)
    return tmp_path


def test_pads_are_sliced_and_stats_guarded(collection):
    dset = ManiSkillDataset("maniskill_pushcube", str(collection))
    assert dset.action_dim == SPEC.action_dim
    assert dset.state_dim == SPEC.state_dim
    assert dset.proprio_dim == 1
    # the constant goal-height column normalizes with std 1, not 0
    assert dset.state_std[27] == 1.0
    assert torch.all(dset.action_std > 0)
    obs, act, state, info = dset[0]
    assert obs["visual"].shape == (T, 3, H, H)
    assert obs["proprio"].shape == (T, 1)
    assert act.shape == (T, SPEC.action_dim)
    assert state.shape == (T, SPEC.state_dim)
    assert info == {}


def test_incoming_convention_is_refused(tmp_path):
    write_collection(tmp_path, action_convention="incoming")
    with pytest.raises(ValueError, match="outgoing"):
        ManiSkillDataset("maniskill_pushcube", str(tmp_path))


def test_loader_entry_point_slices(collection):
    slicers, traj = load_maniskill_slice_train_val(
        transform=None,
        env_name="maniskill_pushcube",
        data_path=str(collection),
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=2,
    )
    assert set(slicers) == {"train", "valid"} and set(traj) == {"train", "valid"}
    assert slicers["train"].action_dim == SPEC.action_dim * 2  # frameskip-concat
    obs, act, state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, H, H)
    assert act.shape == (3, SPEC.action_dim * 2)
    assert state.shape == (3, SPEC.state_dim)
    assert traj["train"].get_seq_length(0) == T


def test_named_splits_resolve_through_manifest(collection):
    _slicers, traj = load_maniskill_slice_train_val(
        transform=None,
        env_name="maniskill_pushcube",
        data_path=str(collection),
        train_splits=["mixed-large"],
        val_splits=["val"],
        num_hist=2,
        num_pred=1,
    )
    assert len(traj["train"]) == 4 and len(traj["valid"]) == 2  # type: ignore[arg-type]
    # val subset episode 0 is global episode 4
    _obs, _act, state, _ = traj["valid"][0]
    base = ManiSkillDataset("maniskill_pushcube", str(collection))
    assert torch.equal(state, base.states[4])
    with pytest.raises(ValueError, match="both"):
        load_maniskill_slice_train_val(
            transform=None,
            env_name="maniskill_pushcube",
            data_path=str(collection),
            train_splits=["mixed-large"],
            val_splits=None,
        )
    with pytest.raises(ValueError, match="not in this collection"):
        load_maniskill_slice_train_val(
            transform=None,
            env_name="maniskill_pushcube",
            data_path=str(collection),
            train_splits=["expert"],
            val_splits=["val"],
        )
