"""maniskill_convert over a synthetic raw mmbench2 layout (plain-dict .pt + PNG strips)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
PIL_Image = pytest.importorskip("PIL.Image")

from jepa_agent.data.envs.maniskill import ManiSkillDataset  # noqa: E402
from jepa_agent.data.envs.maniskill_convert import convert, env_name_for  # noqa: E402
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
    out = tmp_path / "ms-push-cube-1k"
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

    actions = torch.load(out / "actions.pth", weights_only=True)
    assert actions.shape == (7, T, 16) and not torch.isnan(actions).any()
    # outgoing[t] = incoming[t+1]; the last real step is zero
    a_in, _ = ref["expert"]
    assert torch.equal(actions[0, : T - 1], a_in[1:T])
    assert torch.equal(actions[0, T - 1], torch.zeros(16))
    rewards = torch.load(out / "rewards.pth", weights_only=True)
    assert rewards.shape == (7, T) and rewards[:, 0].abs().sum() == 0

    # frames land per episode, trimmed, THWC uint8, in row order
    _, frames = ref["mixed-a"]
    ep3 = torch.load(out / "obses" / "episode_003.pth", weights_only=True)
    assert ep3.shape == (T, H, H, 3) and ep3.dtype == torch.uint8
    assert torch.equal(ep3, torch.from_numpy(frames[:T]))
    # and each file holds only its own episode, not the regime's whole storage
    # (torch.save of a view would silently write ~200x the bytes)
    assert (out / "obses" / "episode_003.pth").stat().st_size < 1.1 * T * H * H * 3 + 4096

    # and the loader consumes it with the named splits
    dset = ManiSkillDataset("maniskill_pushcube", str(out))
    assert len(dset) == 7 and dset.action_dim == SPEC.action_dim
    assert json.loads((out / "manifest.json").read_text())["env_name"] == "maniskill_pushcube"


def test_convert_refuses_live_padding_in_expert(raw, tmp_path):
    root, _ = raw
    # rewrite the expert regime with live noise past the real width
    import shutil

    shutil.rmtree(root / "expert")
    write_regime(root / "expert", 3, live_pad=True, seed=9)
    with pytest.raises(ValueError, match="drives action dims"):
        convert(root, TASK, ["expert"], tmp_path / "bad")
    assert not (tmp_path / "bad" / "states.pth").exists()


def test_convert_refuses_nonempty_out_without_overwrite(raw, tmp_path):
    root, _ = raw
    out = tmp_path / "coll"
    convert(root, TASK, ["expert"], out)
    with pytest.raises(FileExistsError):
        convert(root, TASK, ["expert"], out)
    convert(root, TASK, ["expert"], out, overwrite=True)
