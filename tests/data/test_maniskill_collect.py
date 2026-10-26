"""The ManiSkill collectors: configuration checks, action transforms, pickup retention,
and (env tier) real collections from stub policies."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.collection import CollectionDataset  # noqa: E402
from jepa_agent.data.envs.maniskill.collect import (  # noqa: E402
    TASK_ACTORS,
    CollectionConfig,
    Collector,
    Split,
    Transform,
    collect,
    retained_pickup,
    transform_action,
)
from jepa_agent.data.envs.maniskill.ppo import official_checkpoint  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

CUBE_TASKS = [
    "maniskill_pickcube",
    "maniskill_pickcube_pose",
    "maniskill_pokecube",
    "maniskill_pullcube",
    "maniskill_pushcube",
    "maniskill_stackcube",
]


def fake_checkpoint(path: Path, *, task: str, bias: float = 0.0, logstd: float = -20.0) -> None:
    """A policy whose actor has all-zero weights, so its mean action is ``bias``."""
    spec = TASKS[task]
    state = {}
    for head, out in (("critic", 1), ("actor_mean", spec.action_dim)):
        dims = [(spec.state_dim, 256), (256, 256), (256, 256), (256, out)]
        for index, (i, o) in zip((0, 2, 4, 6), dims, strict=True):
            state[f"{head}.{index}.weight"] = torch.zeros(o, i)
            state[f"{head}.{index}.bias"] = torch.zeros(o)
    state["actor_mean.6.bias"] = torch.full((spec.action_dim,), bias)
    state["actor_logstd"] = torch.full((1, spec.action_dim), logstd)
    torch.save(official_checkpoint(task, state), path)


def test_every_cube_task_has_recorded_actors() -> None:
    assert set(CUBE_TASKS) <= set(TASK_ACTORS)


def test_pickup_requires_contact_and_consecutive_retention() -> None:
    heights = np.full(6, 0.08)
    assert not retained_pickup(heights=heights, grasped=np.zeros(6), threshold=0.04, duration=3)
    assert not retained_pickup(
        heights=heights, grasped=np.array([1, 1, 0, 1, 1, 0]), threshold=0.04, duration=3
    )
    assert retained_pickup(
        heights=heights, grasped=np.array([0, 1, 1, 1, 0, 0]), threshold=0.04, duration=3
    )


def test_config_rejects_bad_collections(tmp_path: Path) -> None:
    splits = (Split("train", 0, 2),)
    common: dict[str, Any] = dict(
        output=tmp_path / "out",
        ppo_dir=tmp_path,
        splits=splits,
        task="maniskill_pullcube",
        collector=Collector.POLICY,
    )
    bad_configs: list[dict[str, Any]] = [
        dict(stages=()),  # no policy
        dict(stages=("close",)),  # not a PPO stage
        dict(stages=("ppo10",), action_repeat=1),
        dict(stages=("ppo10",), splits=(Split("train", 0, 2), Split("train", 9, 2))),
        dict(stages=("ppo10",), success_only=True, attempts=1),  # fewer scenes than episodes
        dict(stages=("ppo10",), splits=(Split("train", None, 2),)),  # nothing to continue
        dict(stages=("ppo10",), transform_prob=1.5),
        dict(stages=("ppo10",), task="maniskill_reach"),  # no actor table
    ]
    for bad in bad_configs:
        with pytest.raises(ValueError):
            CollectionConfig(**(common | bad))
    CollectionConfig(stages=("ppo10",), steps=32, hide_goal=True, **common)


def test_action_transforms_are_bounded_and_do_what_they_say() -> None:
    rng = np.random.default_rng(0)
    action = np.array([0.8, -0.6, 0.3, 1.0], dtype=np.float32)
    previous = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    scaled = transform_action(action, previous, kind=Transform.SCALE, rng=rng)
    assert np.all(np.abs(scaled) <= np.abs(action) + 1e-6)
    np.testing.assert_array_equal(
        transform_action(action, previous, kind=Transform.FLIP, rng=rng), -action
    )
    np.testing.assert_array_equal(
        transform_action(action, previous, kind=Transform.ZERO, rng=rng), 0
    )
    np.testing.assert_array_equal(
        transform_action(action, previous, kind=Transform.REPEAT, rng=rng), previous
    )
    np.testing.assert_array_equal(
        transform_action(action, None, kind=Transform.REPEAT, rng=rng), action
    )
    dropped = transform_action(action, previous, kind=Transform.DROPOUT, rng=rng)
    assert all(d == 0 or d == a for d, a in zip(dropped, action, strict=True))


@pytest.mark.gpu
@pytest.mark.env
@pytest.mark.parametrize("task", CUBE_TASKS)
def test_policy_state_input_equals_maniskill_state_observation(task: str) -> None:
    """The baseline actors act on ManiSkill's flat state obs; it must equal build_state."""
    import gymnasium
    import mani_skill.envs  # noqa: F401

    spec = TASKS[task]
    env = gymnasium.make(
        spec.env_id, obs_mode="state", control_mode=spec.control_mode, sim_backend="cpu"
    )
    try:
        obs, _ = env.reset(seed=11)
        flat = np.asarray(obs.detach().cpu().numpy() if hasattr(obs, "detach") else obs).reshape(-1)
        np.testing.assert_allclose(flat, spec.build_state(env.unwrapped), atol=1e-6)
    finally:
        env.close()


@pytest.mark.gpu
@pytest.mark.env
@pytest.mark.parametrize("task", ["maniskill_pickcube_pose", "maniskill_pushcube"])
def test_real_collections(tmp_path: Path, task: str) -> None:
    ppo_dir = tmp_path / "ppo"
    ppo_dir.mkdir()
    fake_checkpoint(ppo_dir / "ckpt_1.pt", task=task, bias=0.0, logstd=-1.0)
    fake_checkpoint(ppo_dir / "ckpt_final.pt", task=task, bias=-0.5, logstd=-20.0)

    def actions(output: Path, split: str) -> Any:
        return CollectionDataset(
            TASKS[task], task, [output / split], normalize_action=False
        ).actions

    def policy(output: Path, hide_goal: bool = False) -> dict:
        return collect(
            CollectionConfig(
                output=output,
                task=task,
                ppo_dir=ppo_dir,
                collector=Collector.POLICY,
                stages=("ppo1", "ppofinal:det"),
                splits=(Split("train", 3_000_100, 2), Split("val", 3_000_200, 1)),
                steps=32,
                hide_goal=hide_goal,
            )
        )

    summary = policy(tmp_path / "policy")
    assert {name: s["episodes"] for name, s in summary["splits"].items()} == {"train": 2, "val": 1}
    rows = [
        json.loads(line) for line in (tmp_path / "policy/episodes.jsonl").read_text().splitlines()
    ]
    assert [(row["split"], row["stage"]) for row in rows] == [
        ("train", "ppo1"),
        ("train", "ppofinal:det"),
        ("val", "ppo1"),
    ]
    assert all(len(row["physical"]) == 33 for row in rows)
    # The deterministic stage holds its constant command; the stochastic one is reproducible,
    # and hiding the goal marker changes the frames only.
    train = actions(tmp_path / "policy", "train")
    torch.testing.assert_close(train[1, :-1], torch.full_like(train[1, :-1], -0.5), rtol=0, atol=0)
    policy(tmp_path / "hidden", hide_goal=True)
    torch.testing.assert_close(train, actions(tmp_path / "hidden", "train"), rtol=0, atol=0)
    shown = CollectionDataset(TASKS[task], task, [tmp_path / "policy/train"])
    hidden = CollectionDataset(TASKS[task], task, [tmp_path / "hidden/train"])
    torch.testing.assert_close(shown.states, hidden.states, rtol=0, atol=0)
    assert (shown.load_visual_frames(0, [0]) - hidden.load_visual_frames(0, [0])).abs().max() > 0.2
    collect(
        CollectionConfig(
            output=tmp_path / "transformed",
            task=task,
            ppo_dir=ppo_dir,
            collector=Collector.TRANSFORMED,
            stages=("ppofinal:det",),
            splits=(Split("train", 3_000_300, 2),),
            steps=32,
        )
    )
    noisy = actions(tmp_path / "transformed", "train")[:, :-1]
    assert noisy.abs().max() <= 1 and not torch.equal(noisy, torch.full_like(noisy, -0.5))


@pytest.mark.gpu
@pytest.mark.env
def test_success_only_keeps_successful_episodes(tmp_path: Path) -> None:
    task = "maniskill_pullcube"
    ppo_dir = tmp_path / "ppo"
    ppo_dir.mkdir()
    fake_checkpoint(ppo_dir / "ckpt_final.pt", task=task, bias=0.0, logstd=-20.0)
    # A still arm rarely solves a scene: the collection fails loudly instead of keeping failures.
    with pytest.raises(RuntimeError, match="successful episodes"):
        collect(
            CollectionConfig(
                output=tmp_path / "test",
                task=task,
                ppo_dir=ppo_dir,
                collector=Collector.POLICY,
                stages=("ppofinal:det",),
                splits=(Split("0", 3_000_500, 2),),
                success_only=True,
                attempts=2,
                steps=8,
            )
        )
