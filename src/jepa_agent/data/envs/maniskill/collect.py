"""Collect ManiSkill episodes from ManiSkill3's PPO baseline.

Two collectors share one recording loop:

- ``policy``: every episode is the policy rolled out from a fresh seeded scene, sampled
  or (``deterministic``) its mean action.
- ``transformed``: policy episodes with per-episode structured action noise and
  per-step action transforms (Hansen & Wang 2026, App. D).

The policy is :meth:`jepa_agent.data.envs.maniskill.ppo.PPOPolicy.official`. A
collection is one root with named splits, written in one run; ``success_only`` keeps
the episodes that hold the task's success at their last frame (held-out test
episodes), and ``hide_goal`` records the frames without the goal marker. Each task's
recorded actors are one row of :data:`TASK_ACTORS`.
"""

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_agent.data.collection import CollectionWriter, Episode
from jepa_agent.data.envs.maniskill.ppo import OFFICIAL_REVISION, PPOPolicy
from jepa_agent.envs.maniskill.state import TASKS, as_numpy
from jepa_agent.envs.maniskill.wrapper import ManiSkillAgentEnv

log = logging.getLogger(__name__)


class Collector(StrEnum):
    POLICY = "policy"
    TRANSFORMED = "transformed"  # policy + per-episode structured noise + per-step transforms


class NoiseMode(StrEnum):
    """Per-episode structured noise on a policy's actions (Hansen & Wang 2026, App. D)."""

    NONE = "none"
    GAUSSIAN = "gaussian"
    OU = "ou"  # Ornstein-Uhlenbeck, temporally correlated
    MIXTURE = "mixture"  # convex mixture with a uniform-random policy


class Transform(StrEnum):
    """Per-step action transformations that create counterfactual transitions."""

    SCALE = "scale"  # multiply by a factor in [0, 1]
    DROPOUT = "dropout"  # zero each dimension with probability 1/2
    FLIP = "flip"  # negate
    ZERO = "zero"  # all-zero action
    REPEAT = "repeat"  # repeat the previous action


def transform_action(
    action: np.ndarray,
    previous: np.ndarray | None,
    *,
    kind: Transform,
    rng: np.random.Generator,
) -> np.ndarray:
    out = action.astype(np.float32).copy()
    if kind == Transform.SCALE:
        out *= float(rng.uniform(0.0, 1.0))
    elif kind == Transform.DROPOUT:
        out *= (rng.uniform(size=out.shape) < 0.5).astype(np.float32)
    elif kind == Transform.FLIP:
        out = -out
    elif kind == Transform.ZERO:
        out[:] = 0.0
    elif kind == Transform.REPEAT:
        out = (previous if previous is not None else action).astype(np.float32).copy()
    return np.clip(out, -1.0, 1.0)


@dataclass(frozen=True, kw_only=True)
class TaskActors:
    """Attributes of the unwrapped env whose poses each frame's physical record keeps."""

    approach_actor: str  # what the gripper reaches for (grasp flag)
    moved_actor: str  # what the task moves (displacement, lift)


TASK_ACTORS: dict[str, TaskActors] = {
    "maniskill_pickcube": TaskActors(approach_actor="cube", moved_actor="cube"),
    "maniskill_pickcube_pose": TaskActors(approach_actor="cube", moved_actor="cube"),
    "maniskill_pokecube": TaskActors(approach_actor="peg", moved_actor="cube"),
    "maniskill_pullcube": TaskActors(approach_actor="obj", moved_actor="obj"),
    "maniskill_pushcube": TaskActors(approach_actor="obj", moved_actor="obj"),
    "maniskill_stackcube": TaskActors(approach_actor="cubeA", moved_actor="cubeA"),
}


@dataclass(frozen=True)
class Split:
    """One split of a collection: ``episodes`` episodes from scene seed ``seed_start`` on,
    or (``None``) from the seed after the previous split's last episode."""

    name: str
    seed_start: int | None
    episodes: int


@dataclass(frozen=True, kw_only=True)
class CollectionConfig:
    output: Path  # the collection root; every split is written in one run
    task: str
    collector: Collector
    splits: tuple[Split, ...]
    deterministic: bool = False  # the policy's mean action instead of a sample
    success_only: bool = False  # keep only episodes that end in the task's success
    attempts: int = 0  # success_only: scenes tried per split, from its seed_start
    steps: int = 48
    image_size: int = 224
    action_repeat: int = 2
    pickup_height: float = 0.04
    retention_steps: int = 3
    hide_goal: bool = False  # record the frames without the task's goal marker
    # Transformed collector: structured-noise menu and per-step transform probability.
    noise_modes: tuple[NoiseMode, ...] = tuple(NoiseMode)
    noise_std: float = 0.15
    ou_rho: float = 0.8
    mixture_alpha: tuple[float, float] = (0.3, 0.9)
    transform_prob: float = 0.3

    def __post_init__(self) -> None:
        if self.task not in TASK_ACTORS:
            raise ValueError(f"No actor table for {self.task}; known: {sorted(TASK_ACTORS)}")
        if not self.splits or any(split.episodes <= 0 for split in self.splits):
            raise ValueError("Need at least one split, each with positive episodes")
        if len({split.name for split in self.splits}) != len(self.splits):
            raise ValueError("Split names must be distinct")
        if self.splits[0].seed_start is None:
            raise ValueError("The first split needs a seed_start")
        if self.success_only and any(self.attempts < split.episodes for split in self.splits):
            raise ValueError("success_only needs at least as many attempts as episodes")
        # each split's scene seeds: no scene may land in two splits (train and val alike)
        seeds: list[tuple[str, tuple[int, int]]] = []
        start = 0
        for split in self.splits:
            start = start if split.seed_start is None else split.seed_start
            stop = start + (self.attempts if self.success_only else split.episodes)
            for name, (lo, hi) in seeds:
                if start < hi and lo < stop:
                    raise ValueError(
                        f"split {split.name!r} seeds [{start}, {stop}) overlap "
                        f"{name!r}'s [{lo}, {hi})"
                    )
            seeds.append((split.name, (start, stop)))
            start = stop
        if not 0 <= self.transform_prob <= 1:
            raise ValueError("transform_prob must be a probability")
        if self.action_repeat != 2:
            raise ValueError("Collections share action_repeat=2")


def retained_pickup(
    *, heights: np.ndarray, grasped: np.ndarray, threshold: float, duration: int
) -> bool:
    """Whether the object stays grasped at least ``threshold`` above its start for
    ``duration`` consecutive frames."""
    qualifies = (heights >= threshold) & grasped.astype(bool)
    if len(qualifies) < duration:
        return False
    return bool(
        np.any(
            np.convolve(qualifies.astype(int), np.ones(duration, dtype=int), "valid") == duration
        )
    )


def episode_generator(seed: int) -> torch.Generator:
    """One reproducible policy-noise stream per scene seed."""
    entropy = np.random.SeedSequence([seed, 0]).generate_state(1, dtype=np.uint64)[0]
    return torch.Generator().manual_seed(int(entropy % (2**63 - 1)))


def physical_record(base: Any, actors: TaskActors) -> dict[str, Any]:
    approach_actor = getattr(base, actors.approach_actor)
    moved_actor = getattr(base, actors.moved_actor)
    return {
        "tcp_position": as_numpy(base.agent.tcp.pose.p).tolist(),
        "approach_position": as_numpy(approach_actor.pose.p).tolist(),
        "moved_position": as_numpy(moved_actor.pose.p).tolist(),
        "moved_linear_velocity": as_numpy(moved_actor.get_linear_velocity()).tolist(),
        "moved_angular_velocity": as_numpy(moved_actor.get_angular_velocity()).tolist(),
        "finger_qpos": as_numpy(base.agent.robot.get_qpos())[-2:].tolist(),
        "is_grasped": bool(as_numpy(base.agent.is_grasping(approach_actor))),
        "native_success": bool(as_numpy(base.evaluate()["success"])),
    }


def settings(config: CollectionConfig) -> dict[str, Any]:
    """How a collection was made, recorded in each split's source: every setting of
    ``config`` but the output and splits, the ManiSkill version and the PPO checkpoint's
    pinned revision."""
    import mani_skill

    values = {f.name: getattr(config, f.name) for f in fields(config)}
    del values["output"], values["splits"]
    return json.loads(json.dumps(values)) | {  # enums and tuples as JSON values
        "maniskill_version": mani_skill.__version__,
        "policy_revision": OFFICIAL_REVISION,
    }


def collect(config: CollectionConfig) -> dict[str, Any]:
    """Write every split of ``config`` into ``config.output`` (refused if it holds a
    collection), with ``episodes.jsonl`` (one physical record per kept episode) and
    ``summary.json`` at its root."""
    task = TASKS[config.task]
    # first, so a refused output or a second run on it stops before anything is done
    writer = CollectionWriter(task, config.task, config.output)
    # per-episode records stream beside the output until the collection is written
    log_path = writer.final.with_name(writer.final.name + ".episodes.jsonl")
    if log_path.exists():  # an interrupted run's records: kept aside, never deleted
        log_path.rename(log_path.with_name(f"{log_path.name}.interrupted-{time.time_ns()}"))
    actors = TASK_ACTORS[config.task]
    env = None
    try:
        env = ManiSkillAgentEnv(
            task=config.task,
            image_size=config.image_size,
            action_repeat=config.action_repeat,
            max_episode_steps=(config.steps + 10) * config.action_repeat,
            hide_goal=config.hide_goal,
        )
        return _collect(config, writer, env, actors, log_path)
    except BaseException:
        writer.discard()  # the episodes staged so far
        raise
    finally:
        if env is not None:
            env.close()


def _collect(
    config: CollectionConfig,
    writer: CollectionWriter,
    env: ManiSkillAgentEnv,
    actors: TaskActors,
    log_path: Path,
) -> dict[str, Any]:
    task = TASKS[config.task]
    policy = PPOPolicy.official(config.task)
    records: list[dict[str, Any]] = []
    began = time.monotonic()

    def rollout(seed: int) -> tuple[dict[str, Any], Episode]:
        reset_began = time.monotonic()
        env.close()
        state = env.sample_random_start_state(seed)
        reset_seconds = time.monotonic() - reset_began
        base = env.env.unwrapped
        generator = episode_generator(seed)
        noise_rng = np.random.default_rng([seed, 7])
        noise_mode = (
            config.noise_modes[seed % len(config.noise_modes)]
            if config.collector == Collector.TRANSFORMED
            else NoiseMode.NONE
        )
        mixture_alpha = float(noise_rng.uniform(*config.mixture_alpha))
        ou_state: np.ndarray = np.zeros(env.action_dim)  # float64, as the noise it carries
        previous_action: np.ndarray | None = None
        transform_counts: dict[str, int] = {}
        record = physical_record(base, actors)
        initial_moved = np.asarray(record["moved_position"]).copy()
        frames = [env.frame()]
        states = [state]
        actions: list[np.ndarray] = []
        rewards = [0.0]
        physical = [record]
        for _ in range(config.steps):
            action = policy.act(
                task.build_state(base), deterministic=config.deterministic, generator=generator
            )
            if config.collector == Collector.TRANSFORMED:
                if noise_mode == NoiseMode.GAUSSIAN:
                    action = action + config.noise_std * noise_rng.standard_normal(env.action_dim)
                elif noise_mode == NoiseMode.OU:
                    ou_state = config.ou_rho * ou_state + config.noise_std * np.sqrt(
                        1 - config.ou_rho**2
                    ) * noise_rng.standard_normal(env.action_dim)
                    action = action + ou_state
                elif noise_mode == NoiseMode.MIXTURE:
                    action = mixture_alpha * action + (1 - mixture_alpha) * noise_rng.uniform(
                        -1.0, 1.0, env.action_dim
                    )
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
                if noise_rng.uniform() < config.transform_prob:
                    kind = Transform(list(Transform)[noise_rng.integers(len(Transform))])
                    action = transform_action(action, previous_action, kind=kind, rng=noise_rng)
                    transform_counts[kind.value] = transform_counts.get(kind.value, 0) + 1
                previous_action = action
            reward = 0.0
            for _ in range(config.action_repeat):
                _, step_reward, terminated, truncated, info = env.env.step(action)
                reward += float(as_numpy(step_reward))
                if bool(as_numpy(truncated)) or (
                    bool(as_numpy(terminated)) and not bool(as_numpy(info["success"]))
                ):
                    raise RuntimeError("Unexpected episode boundary; refusing a reset transition")
            actions.append(action)
            frames.append(env.frame())
            states.append(task.build_state(base))
            rewards.append(reward)
            physical.append(physical_record(base, actors))
        moved = np.array([row["moved_position"] for row in physical])
        heights = moved[:, 2] - initial_moved[2]
        displacement = np.linalg.norm(moved[:, :2] - initial_moved[:2], axis=1)
        grasped = np.array([row["is_grasped"] for row in physical])
        transformed = config.collector == Collector.TRANSFORMED
        summary = {
            "seed": seed,
            "task": config.task,
            "collector": config.collector.value,
            "deterministic": config.deterministic,
            "noise_mode": noise_mode.value if transformed else None,
            "transforms": transform_counts if transformed else None,
            "initial_state_sha256": hashlib.sha256(
                np.asarray(states[0], dtype=np.float64).tobytes()
            ).hexdigest(),
            "native_success_any": any(row["native_success"] for row in physical),
            "native_success_final": physical[-1]["native_success"],
            "retained_pickup": retained_pickup(
                heights=heights,
                grasped=grasped,
                threshold=config.pickup_height,
                duration=config.retention_steps,
            ),
            "max_object_height_delta": float(heights.max()),
            "max_object_displacement": float(displacement.max()),
            "final_object_displacement": float(displacement[-1]),
            "grasped_frames": int(grasped.sum()),
            "wrapper_transitions": config.steps,
            "reset_seconds": reset_seconds,
            "physical": physical,
        }
        actions.append(np.zeros(env.action_dim, dtype=np.float32))
        episode = Episode(
            states=torch.tensor(np.stack(states), dtype=torch.float32),
            actions=torch.tensor(np.stack(actions), dtype=torch.float32),
            rewards=torch.tensor(rewards, dtype=torch.float32),
            frames=torch.from_numpy(np.stack(frames)),
        )
        return summary, episode

    next_seed = 0

    def episodes(split: Split) -> Iterator[Episode]:
        nonlocal next_seed
        kept = 0
        start = next_seed if split.seed_start is None else split.seed_start
        for attempt in range(config.attempts if config.success_only else split.episodes):
            next_seed = start + attempt + 1
            summary, episode = rollout(start + attempt)
            if config.success_only and not summary["native_success_final"]:
                continue
            summary |= {"split": split.name, "episode_id": kept}
            records.append(summary)
            with log_path.open("a") as stream:
                stream.write(json.dumps(summary) + "\n")
            log.info(json.dumps({k: v for k, v in summary.items() if k != "physical"}))
            yield episode
            kept += 1
            if kept == split.episodes:
                return
        raise RuntimeError(
            f"{split.name}: {kept} successful episodes in {config.attempts} scenes; "
            f"need {split.episodes}"
        )

    recorded = settings(config)
    for split in config.splits:
        writer.add_split(split.name, episodes(split), source=recorded)
    result: dict[str, Any] = {
        "collector": config.collector.value,
        "deterministic": config.deterministic,
        "elapsed_seconds": time.monotonic() - began,
        "splits": {},
    }
    for split in config.splits:
        rows = [row for row in records if row["split"] == split.name]
        result["splits"][split.name] = {
            "episodes": len(rows),
            "seeds": [rows[0]["seed"], rows[-1]["seed"]],
            "success_final": float(np.mean([row["native_success_final"] for row in rows])),
            "success_any": float(np.mean([row["native_success_any"] for row in rows])),
        }
    reports = {"episodes.jsonl": log_path.read_text(), "summary.json": json.dumps(result, indent=2)}
    writer.write(config.task, extras=reports)  # the reports listed in the manifest too
    log_path.unlink()
    log.info(json.dumps(result))
    return result
