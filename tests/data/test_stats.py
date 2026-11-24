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
    resolve_stats,
    stats_of,
)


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
