"""Synthetic tensor loader tests: no simulator or rendered data."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from jepa_agent.data.envs.point_maze_ego import (  # noqa: E402
    load_point_maze_ego_planning,
    load_point_maze_ego_train_val,
)


@pytest.fixture
def collections(tmp_path):
    paths = {}
    for split, offset in (("train", 0), ("valid", 100)):
        root = tmp_path / split
        (root / "obses").mkdir(parents=True)
        torch.save(torch.arange(42).reshape(1, 6, 7).float() + offset, root / "states.pth")
        torch.save(torch.arange(60).reshape(1, 6, 10).float(), root / "actions.pth")
        torch.save(torch.tensor([6]), root / "seq_lengths.pth")
        torch.save(torch.zeros(6, 2, 2, 3, dtype=torch.uint8), root / "obses/episode_000.pth")
        paths["data_path" if split == "train" else "valid_data_path"] = str(root)
    return paths


def test_independent_splits_and_packed_training_actions(collections):
    slices, datasets = load_point_maze_ego_train_val(**collections, num_hist=2, num_pred=1)
    assert len(slices["train"]) == len(slices["valid"]) == 4
    train, valid = datasets["train"], datasets["valid"]
    torch.testing.assert_close(valid.states, train.states + 100)
    assert train.action_dim == valid.action_dim == 10
    assert slices["train"].action_dim == 10
    torch.testing.assert_close(train.proprios, train.states)
    train.load_visual_frames(0, [1, 3])
    cached = train._episode_cache[0]
    train.load_visual_frames(0, [2])
    assert train._episode_cache[0] is cached


def test_planning_exposes_raw_width_without_repacking(collections):
    _, datasets = load_point_maze_ego_planning(**collections, frameskip=5, num_hist=1)
    for dataset in datasets.values():
        assert dataset.action_dim == 2 and dataset.stored_frameskip == 5
        assert dataset.actions.shape == (1, 6, 10)
        torch.testing.assert_close(dataset.action_mean, torch.zeros(2))
        torch.testing.assert_close(dataset.action_std, torch.ones(2))


@pytest.mark.parametrize("frameskip", [0, 3])
def test_planning_rejects_wrong_cadence(collections, frameskip):
    with pytest.raises(ValueError):
        load_point_maze_ego_planning(**collections, frameskip=frameskip)


def test_rejects_same_split_and_normalization(collections):
    with pytest.raises(ValueError, match="independent"):
        load_point_maze_ego_train_val(
            data_path=collections["data_path"], valid_data_path=collections["data_path"]
        )
    with pytest.raises(ValueError, match="raw actions"):
        load_point_maze_ego_train_val(**collections, normalize_action=True)
