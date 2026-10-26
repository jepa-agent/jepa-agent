"""PPO policies for the ManiSkill collectors: stage tokens, acting, and ManiSkill3's
baseline checkpoints wrapped for a registry task (the Hub download is stubbed)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.maniskill import ppo  # noqa: E402
from jepa_agent.data.envs.maniskill.ppo import (  # noqa: E402
    OFFICIAL_REVISION,
    PPOPolicy,
    fetch_official,
    official_checkpoint,
    official_path,
    parse_stage,
    stage_checkpoint,
)
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402


def agent_state_dict(obs_dim: int, action_dim: int, *, bias: float = 0.0, logstd: float = -20.0):
    """The baseline ``Agent``'s state dict: all-zero weights, so the actor's mean is its bias."""
    state = {}
    for head, out in (("critic", 1), ("actor_mean", action_dim)):
        dims = [(obs_dim, 256), (256, 256), (256, 256), (256, out)]
        for index, (i, o) in zip((0, 2, 4, 6), dims, strict=True):
            state[f"{head}.{index}.weight"] = torch.zeros(o, i)
            state[f"{head}.{index}.bias"] = torch.zeros(o)
    state["actor_mean.6.bias"] = torch.full((action_dim,), bias)
    state["actor_logstd"] = torch.full((1, action_dim), logstd)
    return state


def episode_generator(seed: int):
    return torch.Generator().manual_seed(seed)


def test_stage_tokens_parse_and_resolve_checkpoints(tmp_path: Path) -> None:
    assert parse_stage("ppo65") == ("65", False)
    assert parse_stage("ppofinal:det") == ("final", True)
    with pytest.raises(ValueError):
        parse_stage("close_lift")
    (tmp_path / "ckpt_65.pt").touch()
    assert stage_checkpoint(tmp_path, "ppo65:det") == tmp_path / "ckpt_65.pt"
    with pytest.raises(FileNotFoundError):
        stage_checkpoint(tmp_path, "ppo70")


def test_policy_acts_in_bounds_and_reproducibly() -> None:
    spec = TASKS["maniskill_pullcube"]
    checkpoint = official_checkpoint(
        "maniskill_pullcube",
        agent_state_dict(spec.state_dim, spec.action_dim, bias=0.3, logstd=-1.0),
    )
    policy = PPOPolicy(checkpoint)
    assert (policy.obs_dim, policy.action_dim, policy.iteration) == (35, 7, "official")
    state = np.zeros(35)
    np.testing.assert_allclose(
        policy.act(state, deterministic=True, generator=None), np.full(7, 0.3, dtype=np.float32)
    )
    first = policy.act(state, deterministic=False, generator=episode_generator(5))
    again = policy.act(state, deterministic=False, generator=episode_generator(5))
    other = policy.act(state, deterministic=False, generator=episode_generator(6))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert first.min() >= -1 and first.max() <= 1
    with pytest.raises(ValueError):
        policy.act(np.zeros(42), deterministic=True, generator=None)
    with pytest.raises(ValueError, match="explicit generator"):
        policy.act(state, deterministic=False, generator=None)


def test_official_checkpoints_follow_the_task_table() -> None:
    assert official_path(TASKS["maniskill_pushcube"]) == (
        "demos/PushCube-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt"
    )
    # the 7-D PickCube reads the pd_ee_delta_pose checkpoint, mmbench2's 4-D one the other
    assert official_path(TASKS["maniskill_pickcube_pose"]).endswith("ppo_pd_ee_delta_pose_ckpt.pt")
    assert official_path(TASKS["maniskill_pickcube"]).endswith("ppo_pd_ee_delta_pos_ckpt.pt")
    spec = TASKS["maniskill_pickcube_pose"]
    checkpoint = official_checkpoint(
        "maniskill_pickcube_pose", agent_state_dict(spec.state_dim, spec.action_dim)
    )
    assert checkpoint["control_mode"] == "pd_ee_delta_pose" and checkpoint["obs_dim"] == 42
    assert OFFICIAL_REVISION in checkpoint["source"]
    # a checkpoint for another state width fails before anything is written
    with pytest.raises(RuntimeError, match="size mismatch"):
        official_checkpoint("maniskill_pushcube", agent_state_dict(42, 7))


def test_fetch_official_writes_the_final_stage(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    spec = TASKS["maniskill_pokecube"]
    source = tmp_path / "baseline.pt"
    torch.save(agent_state_dict(spec.state_dim, spec.action_dim, bias=-0.2), source)
    asked: dict[str, str] = {}

    def fake_download(repo_id, filename, *, repo_type, revision):
        asked.update(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision)
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    path = fetch_official("maniskill_pokecube", tmp_path / "pokecube")
    assert path == tmp_path / "pokecube" / "ckpt_final.pt"
    assert asked == {
        "repo_id": ppo.OFFICIAL_REPO,
        "filename": "demos/PokeCube-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt",
        "repo_type": "dataset",
        "revision": OFFICIAL_REVISION,
    }
    policy = PPOPolicy.load(stage_checkpoint(tmp_path / "pokecube", "ppofinal:det"))
    assert policy.task == "maniskill_pokecube"
    np.testing.assert_allclose(
        policy.act(np.zeros(spec.state_dim), deterministic=True, generator=None), -0.2
    )
    with pytest.raises(ValueError, match="Unknown ManiSkill task"):
        fetch_official("maniskill_nothing", tmp_path)
