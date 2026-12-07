"""Collect the registered rope task through its AgentEnv into LeRobot v3.0 splits."""

import argparse
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import cast

import numpy as np
import torch

from jepa_agent.data.collection import CollectionWriter, Episode
from jepa_agent.data.lerobot import collection_out
from jepa_agent.envs.isaaclab import require_isaaclab
from jepa_agent.envs.isaaclab.rope import state as rope_state
from jepa_agent.envs.isaaclab.rope.vector import RopeVectorAgentEnv
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv
from jepa_agent.envs.registration import make_env
from jepa_agent.hub import sha256_file, write_checksums

log = logging.getLogger(__name__)


def _collect_episode(env: RopeAgentEnv, seed: int, pushes: int) -> Episode:
    """Record every push boundary, including the initial frame and terminal zero action."""
    start_stream, action_stream = np.random.SeedSequence(seed).spawn(2)
    start_seed = int(start_stream.generate_state(1)[0])
    start = env.sample_random_start_state(start_seed)
    obs, state = env.reset(seed=start_seed, state=start)
    rng = np.random.default_rng(action_stream)
    frames, state_rows, proprio_rows, action_rows = [], [], [], []
    for t in range(pushes + 1):
        frames.append(np.asarray(obs["visual"]).copy())
        state_rows.append(np.asarray(state).copy())
        proprio_rows.append(np.asarray(obs["proprio"]).copy())
        if t == pushes:
            action_rows.append(np.zeros(env.action_dim, dtype=np.float32))
            break
        action = env.sample_random_action(int(rng.integers(0, 2**32)), state)
        if (
            action.shape != (env.action_dim,)
            or not np.isfinite(action).all()
            or (action < env.action_low).any()
            or (action > env.action_high).any()
        ):
            raise ValueError("sampler produced an invalid push")
        action_rows.append(action.copy())
        next_obs, next_states = env.step(action[None])
        obs = {key: value[0] for key, value in next_obs.items()}
        state = next_states[0]
    states, actions, proprios = (
        np.stack(values) for values in (state_rows, action_rows, proprio_rows)
    )
    if not all(np.isfinite(values).all() for values in (states, actions, proprios)):
        raise ValueError("nonfinite state/action/proprio in collected episode")
    log.info("collected seed=%d (%d pushes)", seed, pushes)
    return Episode(
        states=torch.from_numpy(states),
        actions=torch.from_numpy(actions),
        rewards=torch.zeros(pushes + 1),
        proprio=torch.from_numpy(proprios),
        frames=torch.from_numpy(np.stack(frames)),
    )


def _collect_episodes(env: RopeVectorAgentEnv, seeds: list[int], pushes: int) -> Iterator[Episode]:
    """Collect native batches, padding the final batch without publishing its padding."""
    for offset in range(0, len(seeds), env.num_envs):
        batch = seeds[offset : offset + env.num_envs]
        padded = batch + [batch[-1]] * (env.num_envs - len(batch))
        streams = [np.random.SeedSequence(seed).spawn(2) for seed in padded]
        starts = [int(start.generate_state(1)[0]) for start, _ in streams]
        rngs = [np.random.default_rng(action) for _, action in streams]
        obs, states = env.reset(starts, env.sample_random_start_state(starts))
        frames, state_rows, proprio_rows, action_rows = [], [], [], []
        for t in range(pushes + 1):
            frames.append(np.asarray(obs["visual"]).copy())
            state_rows.append(np.asarray(states).copy())
            proprio_rows.append(np.asarray(obs["proprio"]).copy())
            if t == pushes:
                action_rows.append(np.zeros((env.num_envs, env.action_dim), dtype=np.float32))
                break
            actions = env.sample_random_action(
                [int(rng.integers(0, 2**32)) for rng in rngs], states
            )
            if (
                actions.shape != (env.num_envs, env.action_dim)
                or not np.isfinite(actions).all()
                or (actions < env.action_low).any()
                or (actions > env.action_high).any()
            ):
                raise ValueError("sampler produced an invalid push")
            action_rows.append(actions.copy())
            next_obs, next_states = env.step(actions[:, None])
            obs = {key: value[:, 0] for key, value in next_obs.items()}
            states = next_states[:, 0]
        states, actions, proprios = (
            np.stack(values, axis=1) for values in (state_rows, action_rows, proprio_rows)
        )
        if not all(np.isfinite(values).all() for values in (states, actions, proprios)):
            raise ValueError("nonfinite state/action/proprio in collected episode")
        images = np.stack(frames, axis=1)
        for i, seed in enumerate(batch):
            log.info("collected seed=%d (%d pushes, batch=%d)", seed, pushes, env.num_envs)
            yield Episode(
                states=torch.from_numpy(states[i]),
                actions=torch.from_numpy(actions[i]),
                rewards=torch.zeros(pushes + 1),
                proprio=torch.from_numpy(proprios[i]),
                frames=torch.from_numpy(images[i]),
            )


def _provenance(env: RopeAgentEnv | RopeVectorAgentEnv, seed: int, pushes: int) -> dict:
    """Snapshot generator sources and runtime versions before simulation starts."""
    rope = Path(rope_state.__file__).parent
    sources = [Path(__file__), *rope.glob("*.py"), *rope.parent.glob("*.py")]
    return {
        "policy": "registered env.sample_random_action, resampled after each push",
        "seed": seed,
        "random_streams": "SeedSequence(episode_seed).spawn(2): start, actions",
        "pushes_per_episode": pushes,
        "scene_config": asdict(env.scene_config),
        "versions": {
            name: version(name)
            for name in ("jepa-agent", "isaaclab", "newton", "warp-lang", "torch")
        },
        "source_sha256": {f"{p.parent.name}/{p.name}": sha256_file(p) for p in sources},
        "time_base": "one completed push per frame; playback FPS is not simulated seconds",
    }


@contextmanager
def _claim_output(out: Path) -> Iterator[None]:
    """Keep another collector from deleting this run's staging or converted files."""
    out.parent.mkdir(parents=True, exist_ok=True)
    claim = out.parent / f".{out.name}.collecting"
    try:
        claim.mkdir()
    except FileExistsError:
        raise FileExistsError(
            f"{claim} exists: another collector may be active. After confirming none is "
            "running, preserve interrupted artifacts and remove the empty claim with rmdir."
        ) from None
    try:
        for path in (out, out.parent / f".{out.name}.raw", out.parent / f".{out.name}.converting"):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"{path} exists; choose a fresh output to preserve it")
        yield
    finally:
        claim.rmdir()


def collect(
    out: Path, episodes: int = 32, pushes: int = 20, seed: int = 42, num_envs: int = 1
) -> None:
    """Collect whole episodes, split 90/10, and publish only after staged conversion."""
    if episodes < 2 or pushes < 1 or seed < 0 or num_envs < 1:
        raise ValueError("episodes must be >= 2, pushes and num_envs positive, seed non-negative")
    out = collection_out(out)  # the claim and staging folders sit beside the resolved output
    with _claim_output(out):
        require_isaaclab()
        env = (
            RopeVectorAgentEnv(num_envs=num_envs)
            if num_envs > 1
            else cast(RopeAgentEnv, make_env("isaaclab_rope"))
        )
        started = time.monotonic()
        writer: CollectionWriter | None = None
        try:
            try:
                source = _provenance(env, seed, pushes)
                writer = CollectionWriter(rope_state.ROPE_SPEC, "isaaclab_rope", out, fps=1)
                order = np.random.default_rng(seed).permutation(episodes).tolist()
                n_val = max(1, round(episodes * 0.1))
                for split, ids in (("train", order[n_val:]), ("val", order[:n_val])):
                    seeds = [seed + episode for episode in ids]
                    collected = (
                        _collect_episodes(env, seeds, pushes)
                        if isinstance(env, RopeVectorAgentEnv)
                        else (_collect_episode(env, s, pushes) for s in seeds)
                    )
                    writer.add_split(split, collected, {**source, "episode_seeds": seeds})
            finally:
                env.close()
            writer.write(task="isaaclab_rope")
        except BaseException:
            if writer is not None:
                writer.release()  # preserve staging for inspection, while releasing its claim
            raise
        write_checksums(out)
        log.info("wrote %d episodes to %s in %.1fs", episodes, out, time.monotonic() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--pushes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=1, help="native worlds per GPU process")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    collect(**vars(args))


if __name__ == "__main__":
    main()
