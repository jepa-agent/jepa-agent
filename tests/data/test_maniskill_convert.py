"""maniskill.convert over a synthetic raw mmbench2 layout (plain-dict .pt + PNG strips),
and the collection loader over its output (named split datasets, padded widths)."""

import json
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
PIL_Image = pytest.importorskip("PIL.Image")

from jepa_agent.data.envs.maniskill import load_maniskill_slice_train_val  # noqa: E402
from jepa_agent.data.envs.maniskill.convert import convert, env_name_for  # noqa: E402
from jepa_agent.data.lerobot import LeRobotV3Reader  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

TASK = "ms-push-cube"
SPEC = TASKS["maniskill_pushcube"]
T = 5
H = 224  # the converter insists on the collection's 224² frames


def write_regime(root, n_episodes, *, live_pad, strips=2, seed=0):
    """One regime dir: rows grouped by episode, NaN action/reward at t=0, frames as strips."""
    rng = np.random.default_rng(seed)
    n = n_episodes * T
    episode = torch.arange(n_episodes).repeat_interleave(T)
    obs = torch.zeros(n, 128)
    obs[:, : SPEC.state_dim] = torch.from_numpy(rng.normal(size=(n, SPEC.state_dim))).float()
    action = torch.zeros(n, 16)
    action[:, : SPEC.action_dim] = torch.from_numpy(
        rng.uniform(-1, 1, (n, SPEC.action_dim))
    ).float()
    if live_pad:
        action[:, SPEC.action_dim :] = 0.5
    reward = torch.from_numpy(rng.uniform(size=n)).float()
    action[::T] = float("nan")  # incoming convention: no action produced frame 0
    reward[::T] = float("nan")
    root.mkdir(parents=True)
    torch.save(
        {"obs": obs, "action": action, "reward": reward, "episode": episode}, root / f"{TASK}.pt"
    )
    frames = rng.integers(0, 255, (n, H, H, 3), dtype=np.uint8)
    frames[:, 0, 0, 0] = np.arange(n) % 256  # frame id stamp
    for i, chunk in enumerate(np.array_split(frames, strips)):
        strip = np.concatenate(list(chunk), axis=1)  # (H, H*len(chunk), 3)
        PIL_Image.fromarray(strip).save(root / f"{TASK}-{i}.png")
    return action, frames


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    ref = {}
    ref["expert"] = write_regime(root / "expert", 3, live_pad=False, seed=1)
    ref["mixed-a"] = write_regime(root / "mixed-a", 2, live_pad=True, seed=2)
    ref["val-expert"] = write_regime(root / "val" / "expert", 1, live_pad=False, strips=1, seed=3)
    ref["val-mixed-a"] = write_regime(root / "val" / "mixed-a", 1, live_pad=True, strips=1, seed=4)
    return root, ref


def test_env_name_mapping():
    assert env_name_for("ms-pull-cube-tool") == "maniskill_pullcubetool"
    assert env_name_for("ms-pick-banana") == "maniskill_pickbanana"
    with pytest.raises(ValueError):
        env_name_for("mw-reach")


def test_convert_layout_and_conventions(raw, tmp_path):
    root, ref = raw
    out = tmp_path / "collection"
    manifest = convert(root, TASK, ["expert", "mixed-a"], out, val_root=root / "val")

    assert [(e["split"], e["global_range"]) for e in manifest["episode_index_map"]] == [
        ("expert", [0, 2]),
        ("mixed-a", [3, 4]),
        ("val-expert", [5, 5]),
        ("val-mixed-a", [6, 6]),
    ]
    conv = manifest["conventions"]
    assert conv["action"] == "outgoing" and conv["action_dims_real"] == SPEC.action_dim
    assert conv["state_dims_real"] == SPEC.state_dim
    # one split dataset per regime; the raw staging folder is gone
    splits = ["expert", "mixed-a", "val-expert", "val-mixed-a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [".collection.lock", "collection", "raw"]
    assert json.loads((out / "manifest.json").read_text())["splits"] == splits

    expert = LeRobotV3Reader(out / "expert")
    assert expert.sidecar["source_manifest"]["env_name"] == "maniskill_pushcube"
    actions = expert.column("action")
    assert actions.shape == (3, T, 16) and not torch.isnan(actions).any()
    # outgoing[t] = incoming[t+1]; the last real step is zero
    a_in, _ = ref["expert"]
    assert torch.equal(actions[0, : T - 1], a_in[1:T])
    assert torch.equal(actions[0, T - 1], torch.zeros(16))
    rewards = expert.column("reward")
    assert rewards.shape == (3, T, 1) and rewards[:, 0].abs().sum() == 0

    # frames land per episode, in row order
    _, frames = ref["mixed-a"]
    mixed = LeRobotV3Reader(out / "mixed-a")
    assert torch.equal(mixed.frames(0, list(range(T))), torch.from_numpy(frames[:T]))

    # the loader trains on the named training regimes and validates on the held-out
    # ones, at the task's real widths, with one set of statistics for both (here
    # over both sides, so the pinned load below can name the same splits)
    _, trajs = load_maniskill_slice_train_val(
        None,
        "maniskill_pushcube",
        str(out),
        train_splits=["expert", "mixed-a"],
        val_splits=["val-expert", "val-mixed-a"],
        num_hist=2,
        num_pred=1,
        stats_from="train_val",
    )
    train: Any = trajs["train"]
    val: Any = trajs["valid"]
    assert (len(train), len(val)) == (5, 2)
    assert train.action_dim == SPEC.action_dim and train.state_dim == SPEC.state_dim
    assert train.action_mean is val.action_mean
    _obs, act, state, _ = train.get_frames(3, range(T))  # mixed-a's first episode
    assert torch.equal(state, mixed.column("observation.state")[0, :, : SPEC.state_dim])
    want = (mixed.column("action")[0, :, : SPEC.action_dim] - train.action_mean) / train.action_std
    assert torch.allclose(act, want)

    # stats_splits pins the normalization to named splits, whatever is loaded
    _, pinned = load_maniskill_slice_train_val(
        None,
        "maniskill_pushcube",
        str(out),
        train_splits=["mixed-a"],
        val_splits=["val-mixed-a"],
        stats_splits=["expert", "mixed-a", "val-expert", "val-mixed-a"],
    )
    pinned_train: Any = pinned["train"]
    pinned_val: Any = pinned["valid"]
    assert torch.equal(pinned_train.action_mean, train.action_mean)
    assert torch.equal(pinned_val.state_std, val.state_std)


def test_convert_refuses_live_padding_in_expert(raw, tmp_path):
    root, _ = raw
    # rewrite the expert regime with live noise past the real width
    import shutil

    shutil.rmtree(root / "expert")
    write_regime(root / "expert", 3, live_pad=True, seed=9)
    with pytest.raises(ValueError, match="drives action dims"):
        convert(root, TASK, ["expert"], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_convert_refuses_a_regime_linked_in_from_its_output(raw, tmp_path):
    root, _ = raw
    out = tmp_path / "coll"
    convert(root, TASK, ["expert"], out)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "expert").symlink_to(root / "expert")
    (linked / "mixed-a").symlink_to(out)  # a "regime" that is the output itself
    with pytest.raises(ValueError, match="made from"):
        convert(linked, TASK, ["expert", "mixed-a"], out, overwrite=True)


def test_convert_refuses_a_raw_file_linked_in_from_its_output(raw, tmp_path):
    root, _ = raw
    out = tmp_path / "coll"
    convert(root, TASK, ["expert"], out)
    linked = tmp_path / "linked" / "expert"
    linked.mkdir(parents=True)
    for f in (root / "expert").iterdir():  # the regime folder is outside the output ...
        (linked / f.name).symlink_to(f)
    kept = out / "kept.pt"  # ... but one of its files lives in it
    kept.write_bytes((root / "expert" / f"{TASK}.pt").read_bytes())
    (linked / f"{TASK}.pt").unlink()
    (linked / f"{TASK}.pt").symlink_to(kept)
    with pytest.raises(ValueError, match="made from"):
        convert(tmp_path / "linked", TASK, ["expert"], out, overwrite=True)


def test_convert_refuses_nonempty_out_without_overwrite(raw, tmp_path):
    root, _ = raw
    out = tmp_path / "coll"
    convert(root, TASK, ["expert"], out)
    with pytest.raises(FileExistsError):
        convert(root, TASK, ["expert"], out)
    convert(root, TASK, ["expert"], out, overwrite=True)
