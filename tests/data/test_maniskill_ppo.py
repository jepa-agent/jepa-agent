"""ManiSkill3's PPO baseline as a policy: loading at the task's widths, acting, and the
official checkpoint for a registry task (the Hub download is stubbed)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.envs.maniskill import ppo  # noqa: E402
from jepa_agent.data.envs.maniskill.ppo import (  # noqa: E402
    OFFICIAL_REVISION,
    PPOPolicy,
    official_path,
)
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402


def agent_state_dict(task: str, *, bias: float = 0.0, logstd: float = -20.0):
    """The baseline ``Agent``'s state dict at ``task``'s widths: all-zero weights, so the
    actor's mean action is ``bias``."""
    spec = TASKS[task]
    state = {}
    for head, out in (("critic", 1), ("actor_mean", spec.action_dim)):
        dims = [(spec.state_dim, 256), (256, 256), (256, 256), (256, out)]
        for index, (i, o) in zip((0, 2, 4, 6), dims, strict=True):
            state[f"{head}.{index}.weight"] = torch.zeros(o, i)
            state[f"{head}.{index}.bias"] = torch.zeros(o)
    state["actor_mean.6.bias"] = torch.full((spec.action_dim,), bias)
    state["actor_logstd"] = torch.full((1, spec.action_dim), logstd)
    return state


def test_policy_acts_in_bounds_and_reproducibly() -> None:
    policy = PPOPolicy(
        "maniskill_pullcube", agent_state_dict("maniskill_pullcube", bias=0.3, logstd=-1.0)
    )
    assert (policy.obs_dim, policy.action_dim) == (35, 7)
    state = np.zeros(35)
    np.testing.assert_allclose(
        policy.act(state, deterministic=True, generator=None), np.full(7, 0.3, dtype=np.float32)
    )
    first = policy.act(state, deterministic=False, generator=torch.Generator().manual_seed(5))
    again = policy.act(state, deterministic=False, generator=torch.Generator().manual_seed(5))
    other = policy.act(state, deterministic=False, generator=torch.Generator().manual_seed(6))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert first.min() >= -1 and first.max() <= 1
    with pytest.raises(ValueError, match="35-dim state"):
        policy.act(np.zeros(42), deterministic=True, generator=None)
    with pytest.raises(ValueError, match="explicit generator"):
        policy.act(state, deterministic=False, generator=None)


def test_a_state_dict_for_other_widths_fails_to_load() -> None:
    with pytest.raises(RuntimeError, match="size mismatch"):
        PPOPolicy("maniskill_pushcube", agent_state_dict("maniskill_pickcube_pose"))
    with pytest.raises(ValueError, match="Unknown ManiSkill task"):
        PPOPolicy("maniskill_nothing", {})


def test_official_checkpoints_follow_the_task_table() -> None:
    assert official_path(TASKS["maniskill_pushcube"]) == (
        "demos/PushCube-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt"
    )
    # the 7-D PickCube reads the pd_ee_delta_pose checkpoint, mmbench2's 4-D one the other
    assert official_path(TASKS["maniskill_pickcube_pose"]).endswith("ppo_pd_ee_delta_pose_ckpt.pt")
    assert official_path(TASKS["maniskill_pickcube"]).endswith("ppo_pd_ee_delta_pos_ckpt.pt")


def test_official_loads_the_pinned_baseline(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    source = tmp_path / "baseline.pt"
    torch.save(agent_state_dict("maniskill_pokecube", bias=-0.2), source)
    asked: dict[str, str] = {}

    def fake_download(repo_id, filename, *, repo_type, revision):
        asked.update(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision)
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    policy = PPOPolicy.official("maniskill_pokecube")
    assert asked == {
        "repo_id": ppo.OFFICIAL_REPO,
        "filename": "demos/PokeCube-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt",
        "repo_type": "dataset",
        "revision": OFFICIAL_REVISION,
    }
    np.testing.assert_allclose(
        policy.act(np.zeros(policy.obs_dim), deterministic=True, generator=None), -0.2
    )
    with pytest.raises(ValueError, match="Unknown ManiSkill task"):
        PPOPolicy.official("maniskill_nothing")
