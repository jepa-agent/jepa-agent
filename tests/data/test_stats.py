import logging

import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.stats import (  # noqa: E402
    STATS_KEYS,
    as_lists,
    as_tensors,
    by_kind,
    check_stats_source,
    identity_stats,
    normalizes,
    reduce_action_stats,
    require_stats_source,
    resolve_stats,
    stats_of,
)


@pytest.mark.parametrize("width,packed", [(2, 1), (2, 5), (3, 4)])
def test_reduce_action_stats_preserves_each_moves_normalization(width, packed):
    stats = identity_stats(width, 4, 4)
    stats["action_mean"] = torch.arange(width).float().repeat(packed)
    stats["action_std"] = torch.arange(1, width + 1).float().repeat(packed)
    original = {key: value.clone() for key, value in stats.items()}
    reduced = reduce_action_stats(as_lists(stats), width)
    for key in STATS_KEYS:
        expected = original[key][:width] if key.startswith("action_") else original[key]
        assert torch.equal(reduced[key], expected)
        assert torch.equal(stats[key], original[key])


@pytest.mark.parametrize("key", ["action_mean", "action_std"])
def test_reduce_action_stats_refuses_different_moves_or_incompatible_width(key):
    stats = identity_stats(10, 4, 4)
    stats[key][-1] += 0.1
    with pytest.raises(ValueError, match=f"{key}.*packed moves have different statistics"):
        reduce_action_stats(stats, 2)
    with pytest.raises(ValueError, match=f"{key}.*expected a multiple"):
        reduce_action_stats({**identity_stats(10, 4, 4), key: torch.ones(9)}, 2)
    with pytest.raises(ValueError, match="action_dim must be positive"):
        reduce_action_stats(stats, 0)


def _stats(scale=1.0):
    return {
        key: torch.arange(1, 3, dtype=torch.float32) * scale + (0.0 if "mean" in key else 3.0)
        for key in STATS_KEYS
    }


def test_identity_stats_and_kinds():
    stats = identity_stats(2, 3, 4)
    assert stats["action_mean"].shape == (2,) and stats["state_std"].shape == (3,)
    assert torch.equal(stats["proprio_std"], torch.ones(4))
    kinds = by_kind(stats)
    assert set(kinds) == {"action", "state", "proprio"}
    assert torch.equal(kinds["proprio"][0], stats["proprio_mean"])


def test_stats_of_reads_the_six_attributes_and_round_trips_as_lists():
    class Dset:
        pass

    dset = Dset()
    for key, value in _stats().items():
        setattr(dset, key, value)
    stats = stats_of(dset)
    assert set(stats) == set(STATS_KEYS)
    assert all(torch.equal(stats[key], _stats()[key]) for key in STATS_KEYS)
    again = as_tensors(as_lists(stats))
    assert all(torch.equal(again[key], stats[key]) for key in STATS_KEYS)


def test_as_tensors_names_missing_keys():
    with pytest.raises(ValueError, match="action_std"):
        as_tensors({"action_mean": [0.0]})


def test_resolve_stats_keeps_the_computed_without_a_checkpoint():
    computed = _stats()
    assert resolve_stats(computed, None, "x") is computed


def test_resolve_stats_adopts_the_provided_and_warns_when_they_differ(caplog):
    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"):
        same = resolve_stats(_stats(), as_lists(_stats()), "x")
    assert not caplog.records
    assert all(torch.equal(same[key], _stats()[key]) for key in STATS_KEYS)
    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"):
        other = resolve_stats(_stats(), _stats(scale=2.0), "point_maze")
    assert all(torch.equal(other[key], _stats(scale=2.0)[key]) for key in STATS_KEYS)
    assert any(
        "point_maze" in rec.message and "action_mean" in rec.message for rec in caplog.records
    )


def test_resolve_stats_refuses_a_width_mismatch():
    wrong = {key: torch.zeros(5) for key in STATS_KEYS}
    with pytest.raises(ValueError, match="shape"):
        resolve_stats(_stats(), wrong, "x")


def test_check_stats_source():
    check_stats_source("train")
    check_stats_source("train_val")
    with pytest.raises(ValueError, match="stats_from"):
        check_stats_source("val")


def test_resolve_stats_adopts_the_provided_without_comparison_when_nothing_is_computed():
    adopted = resolve_stats(None, as_lists(_stats(scale=2.0)), "x")
    assert all(torch.equal(adopted[key], _stats(scale=2.0)[key]) for key in STATS_KEYS)
    with pytest.raises(ValueError, match="no statistics"):
        resolve_stats(None, None, "x")


def test_require_stats_source(caplog):
    require_stats_source(_stats(), {"normalize_action": True}, "ckpt")  # recorded: fine
    require_stats_source(None, {"normalize_action": False}, "ckpt")  # raw data: fine
    require_stats_source(None, {}, "ckpt")
    with pytest.raises(ValueError, match=r"\+dataset.stats_from=train_val"):
        require_stats_source(None, {"normalize_action": True}, "ckpt")
    with caplog.at_level(logging.WARNING, logger="jepa_agent.data.stats"):
        require_stats_source(None, {"normalize_action": True, "stats_from": "constants"}, "ckpt")
    assert any("stats_from=constants" in rec.message for rec in caplog.records)


def test_as_tensors_refuses_malformed_statistics():
    for bad in ([[1.0, 2.0]], [], [float("nan"), 1.0], [float("inf"), 1.0]):
        stats = {**as_lists(_stats()), "action_std": bad}
        with pytest.raises(ValueError, match="action_std"):
            as_tensors(stats)


def test_normalizes_falls_back_to_the_factory_default():
    assert normalizes({"normalize_action": True}) is True
    assert normalizes({"normalize_action": False, "_target_": "x.y"}) is False
    # the PushT and collection factories default to True; point-maze to False
    assert normalizes({"_target_": "jepa_agent.data.envs.pusht.load_pusht_slice_train_val"})
    # a wrapper that forwards **kwargs to the collection factory counts as normalizing
    assert normalizes({"_target_": "jepa_agent.data.envs.metaworld.load_metaworld_slice_train_val"})
    assert not normalizes(
        {"_target_": "jepa_agent.data.envs.point_maze_ego.load_point_maze_ego_train_val"}
    )
    assert not normalizes(
        {"_target_": "jepa_agent.data.envs.point_maze.load_point_maze_slice_train_val"}
    )
    assert not normalizes({"_target_": "no.such.module.loader"})
    assert not normalizes({})
    with pytest.raises(ValueError, match=r"\+dataset.stats_from"):
        require_stats_source(
            None, {"_target_": "jepa_agent.data.envs.pusht.load_pusht_slice_train_val"}, "ckpt"
        )
