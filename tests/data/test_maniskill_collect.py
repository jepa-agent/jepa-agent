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
from jepa_agent.data.envs.maniskill.ppo import PPOPolicy  # noqa: E402
from jepa_agent.envs.maniskill.state import TASKS  # noqa: E402

CUBE_TASKS = [
    "maniskill_pickcube",
    "maniskill_pickcube_pose",
    "maniskill_pokecube",
    "maniskill_pullcube",
    "maniskill_pushcube",
    "maniskill_stackcube",
]


def stub_official_policy(monkeypatch, *, bias: float = 0.0, logstd: float = -20.0) -> None:
    """Replace the downloaded baseline by an actor with all-zero weights, whose mean action
    is ``bias``."""
    from test_maniskill_ppo import agent_state_dict

    def official(cls, task: str) -> PPOPolicy:
        return cls(task, agent_state_dict(task, bias=bias, logstd=logstd))

    monkeypatch.setattr(PPOPolicy, "official", classmethod(official))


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
        splits=splits,
        task="maniskill_pullcube",
        collector=Collector.POLICY,
    )
    bad_configs: list[dict[str, Any]] = [
        dict(action_repeat=1),
        dict(splits=(Split("train", 0, 2), Split("train", 9, 2))),
        dict(success_only=True, attempts=1),  # fewer scenes than episodes
        dict(splits=(Split("train", None, 2),)),  # nothing to continue
        dict(splits=(Split("train", 0, 4), Split("val", 3, 2))),  # seed 3 in both
        dict(splits=(Split("val", 5, 2), Split("train", 0, 6))),  # train reaches val's seeds
        dict(splits=(Split("train", 0, 2), Split("val", 0, 1)), success_only=True, attempts=3),
        dict(transform_prob=1.5),
        dict(task="maniskill_reach"),  # no actor table
    ]
    for bad in bad_configs:
        with pytest.raises(ValueError):
            CollectionConfig(**(common | bad))
    CollectionConfig(steps=32, hide_goal=True, deterministic=True, **common)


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
def test_real_collections(tmp_path: Path, task: str, monkeypatch) -> None:
    stub_official_policy(monkeypatch, bias=-0.5, logstd=-1.0)

    def actions(output: Path, split: str) -> Any:
        return CollectionDataset(
            TASKS[task], task, [output / split], normalize_action=False
        ).actions

    def policy(output: Path, hide_goal: bool = False, deterministic: bool = False) -> dict:
        return collect(
            CollectionConfig(
                output=output,
                task=task,
                collector=Collector.POLICY,
                splits=(Split("train", 3_000_100, 2), Split("val", 3_000_200, 1)),
                steps=32,
                hide_goal=hide_goal,
                deterministic=deterministic,
            )
        )

    summary = policy(tmp_path / "policy")
    assert {name: s["episodes"] for name, s in summary["splits"].items()} == {"train": 2, "val": 1}
    rows = [
        json.loads(line) for line in (tmp_path / "policy/episodes.jsonl").read_text().splitlines()
    ]
    assert [(row["split"], row["deterministic"]) for row in rows] == [
        ("train", False),
        ("train", False),
        ("val", False),
    ]
    assert all(len(row["physical"]) == 33 for row in rows)
    # the settings it was made with are recorded, and its reports are in its manifest
    source = json.loads((tmp_path / "policy/train/meta/jepa_agent.json").read_text())
    recorded = source["source_manifest"]["sources"][0]
    assert recorded["hide_goal"] is False and recorded["collector"] == "policy"
    assert recorded["policy_revision"] and recorded["maniskill_version"]
    outputs = json.loads((tmp_path / "policy/manifest.json").read_text())["outputs"]
    assert {"episodes.jsonl", "summary.json"} <= set(outputs)
    assert not (tmp_path / "policy.episodes.jsonl").exists()
    # The deterministic policy holds its constant command; the sampled one is reproducible,
    # and hiding the goal marker changes the frames only.
    policy(tmp_path / "mean", deterministic=True)
    mean = actions(tmp_path / "mean", "train")[:, :-1]
    torch.testing.assert_close(mean, torch.full_like(mean, -0.5), rtol=0, atol=0)
    train = actions(tmp_path / "policy", "train")
    assert not torch.equal(train[:, :-1], torch.full_like(train[:, :-1], -0.5))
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
            collector=Collector.TRANSFORMED,
            deterministic=True,
            splits=(Split("train", 3_000_300, 2),),
            steps=32,
        )
    )
    noisy = actions(tmp_path / "transformed", "train")[:, :-1]
    assert noisy.abs().max() <= 1 and not torch.equal(noisy, torch.full_like(noisy, -0.5))


@pytest.mark.gpu
@pytest.mark.env
def test_success_only_keeps_successful_episodes(tmp_path: Path, monkeypatch) -> None:
    task = "maniskill_pullcube"
    stub_official_policy(monkeypatch)
    # A still arm rarely solves a scene: the collection fails loudly instead of keeping failures.
    with pytest.raises(RuntimeError, match="successful episodes"):
        collect(
            CollectionConfig(
                output=tmp_path / "test",
                task=task,
                collector=Collector.POLICY,
                deterministic=True,
                splits=(Split("0", 3_000_500, 2),),
                success_only=True,
                attempts=2,
                steps=8,
            )
        )
    # nothing is left beside the output but the run's lock
    assert sorted(p.name for p in tmp_path.iterdir()) == [".test.lock"]
