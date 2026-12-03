"""Registered-env collection contracts; the fake replaces only the simulator boundary."""

from importlib.metadata import PackageNotFoundError
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("einops")

from jepa_agent.data.envs import isaaclab_rope_collect as collector  # noqa: E402
from jepa_agent.envs.isaaclab.rope.state import ROPE_SPEC  # noqa: E402
from jepa_agent.envs.isaaclab.rope.wrapper import RopeAgentEnv  # noqa: E402


class FakeRope(RopeAgentEnv):
    state_dim = ROPE_SPEC.state_dim
    proprio_dim = ROPE_SPEC.proprio_dim

    def __init__(self):
        super().__init__(image_size=16)
        self.closed = False
        self.close_calls = 0
        self.steps = 0

    def sample_random_start_state(self, seed):
        self.start_seed = seed
        return np.full(self.state_dim, seed % 100, dtype=np.float32)

    def reset(self, seed, state):
        self.current = state.copy()
        return self._obs(), self.current.copy()

    def _obs(self):
        return {
            "visual": np.full((16, 16, 3), int(self.current[0]), dtype=np.uint8),
            "proprio": np.zeros(1, dtype=np.float32),
        }

    def step(self, actions):
        self.steps += 1
        self.current += actions[0, 0]
        return {k: v[None] for k, v in self._obs().items()}, self.current[None].copy()

    def sample_random_action(self, seed, state):
        self.action_seed = seed
        return (
            np.random.default_rng(seed)
            .uniform(self.action_low, self.action_high)
            .astype(np.float32)
        )

    def close(self):
        self.closed = True
        self.close_calls += 1


@pytest.fixture
def fake(monkeypatch):
    env = FakeRope()
    monkeypatch.setattr(collector, "require_isaaclab", lambda: None)
    monkeypatch.setattr(collector, "make_env", lambda name: env)
    monkeypatch.setattr(collector, "version", lambda name: "test-runtime")
    return env


def test_outgoing_actions_match_transitions_and_terminal_is_never_executed(fake):
    ep = collector._collect_episode(fake, seed=42, pushes=3)
    assert fake.steps == 3
    assert ep.states.shape == (4, fake.state_dim)
    assert ep.proprio is not None
    assert ep.proprio.shape == (4, fake.proprio_dim)
    torch.testing.assert_close(ep.states[1:, 0] - ep.states[:-1, 0], ep.actions[:-1, 0])
    assert not ep.actions[-1].any() and not ep.rewards.any()
    assert ep.frames[:, 0, 0, 0].tolist() == ep.states[:, 0].to(torch.uint8).tolist()


@pytest.mark.parametrize("case", ["action", "state"])
def test_nonfinite_data_never_enters_writer(fake, monkeypatch, case):
    if case == "action":
        monkeypatch.setattr(fake, "sample_random_action", lambda *a: np.full(4, np.inf))
    else:
        monkeypatch.setattr(fake, "sample_random_start_state", lambda seed: np.full(84, np.inf))
        monkeypatch.setattr(
            fake,
            "_obs",
            lambda: {"visual": np.zeros((16, 16, 3), np.uint8), "proprio": np.zeros(1)},
        )
    with pytest.raises(ValueError, match=r"invalid|nonfinite"):
        collector._collect_episode(fake, 42, 1)


@pytest.mark.parametrize("name", ["data", ".data.raw", ".data.converting", ".data.collecting"])
def test_existing_outputs_and_staging_are_preserved(tmp_path, name):
    existing = tmp_path / name
    existing.mkdir()
    marker = existing / "preserve"
    marker.write_text("previous run")
    with pytest.raises(FileExistsError):
        collector.collect(tmp_path / "data", episodes=2, pushes=1)
    assert marker.read_text() == "previous run"


def test_provenance_failure_precedes_collection(fake, tmp_path, monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(collector, "version", missing)
    with pytest.raises(PackageNotFoundError):
        collector.collect(tmp_path / "data", episodes=2, pushes=1)
    assert fake.steps == 0 and fake.closed
    assert not list(tmp_path.iterdir())


def test_interruption_leaves_staging_and_no_published_collection(fake, tmp_path, monkeypatch):
    def fail(actions):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(fake, "step", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        collector.collect(tmp_path / "data", episodes=2, pushes=1)
    assert fake.closed and not (tmp_path / "data").exists()
    assert (tmp_path / ".data.raw").exists()


@pytest.fixture
def video_runtime():
    pytest.importorskip("imageio_ffmpeg")
    from jepa_agent.data.video_io import video_decoder_cls

    try:
        video_decoder_cls()
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("mask, mode", [(0o022, 0o644), (0o002, 0o664)])
def test_real_lerobot_conversion_and_training_loader(fake, tmp_path, mask, mode, video_runtime):
    from jepa_agent.data.envs.isaaclab_rope import load_isaaclab_rope_slice_train_val
    from jepa_agent.data.lerobot import LeRobotV3Reader
    from jepa_agent.hub import verify_checksums

    out = tmp_path / "data"
    import os
    import stat

    previous = os.umask(mask)
    try:
        collector.collect(out, episodes=32, pushes=2, seed=42)
    finally:
        os.umask(previous)
    for name in ["manifest.json", "checksums.sha256", "train/meta/info.json"]:
        assert stat.S_IMODE((out / name).stat().st_mode) == mode
    assert fake.closed and fake.close_calls == 1
    assert not (tmp_path / ".data.raw").exists()
    assert verify_checksums(out) == []
    source = LeRobotV3Reader(out / "train").sidecar["source_manifest"]
    train, val = source["sources"]
    assert set(train["episode_seeds"]).isdisjoint(val["episode_seeds"])
    assert set(train["episode_seeds"] + val["episode_seeds"]) == set(range(42, 74))
    assert train["scene_config"] == val["scene_config"]
    assert {"rope/state.py", "rope/vector.py", "envs/isaaclab_rope_collect.py"} <= set(
        train["source_sha256"]
    )
    assert train["versions"]["isaaclab"] == "test-runtime"
    slices, datasets = load_isaaclab_rope_slice_train_val(
        None, str(out), normalize_action=False, num_hist=1, num_pred=1
    )
    assert len(datasets["train"]) == 29 and len(datasets["valid"]) == 3
    data = datasets["train"]
    from jepa_agent.data.collection import CollectionDataset

    assert isinstance(data, CollectionDataset)
    assert data.states.shape == (29, 3, 84)
    assert data.actions.shape == (29, 3, 4)
    assert data.proprios.shape == (29, 3, 1)
    obs, actions, states, _ = data[0]
    assert obs["visual"].shape == (3, 3, 16, 16)
    torch.testing.assert_close(
        obs["visual"][:, 0, 0, 0] * 255, states[:, 0].to(torch.uint8).float()
    )
    assert len(slices["train"]) == 58
    assert not actions[-1].any()


def test_simultaneous_collector_cannot_enter_or_delete_owned_staging(tmp_path):
    out = tmp_path / "data"
    with collector._claim_output(out):
        staging = tmp_path / ".data.raw"
        staging.mkdir()
        (staging / "preserve").write_text("active run")
        with pytest.raises(FileExistsError):
            collector.collect(out, episodes=2, pushes=1)
        assert (staging / "preserve").read_text() == "active run"
    assert not (tmp_path / ".data.collecting").exists()


def test_the_output_is_resolved_before_it_is_claimed(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        collector.collect(tmp_path / "data", episodes=2, pushes=1)
    # "x/.." names tmp_path/real: the claim sits beside that folder, not inside it
    with pytest.raises(FileExistsError, match="choose a fresh output"):
        collector.collect(tmp_path / "real" / "x" / "..", episodes=2, pushes=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "real"]


def test_episode_seed_separates_start_and_push_streams(fake):
    first = collector._collect_episode(fake, seed=42, pushes=1)
    assert fake.start_seed != 42
    assert fake.action_seed != int(np.random.default_rng(42).integers(0, 2**32))
    second = collector._collect_episode(fake, seed=42, pushes=1)
    torch.testing.assert_close(first.states, second.states)
    torch.testing.assert_close(first.actions, second.actions)


def test_checksum_interruption_can_be_recovered_without_recollection(
    fake, tmp_path, monkeypatch, video_runtime
):
    from jepa_agent.hub import verify_checksums, write_checksums

    def interrupt(out):
        raise RuntimeError("interrupted before checksums")

    monkeypatch.setattr(collector, "write_checksums", interrupt)
    out = tmp_path / "data"
    with pytest.raises(RuntimeError, match="before checksums"):
        collector.collect(out, episodes=2, pushes=1)
    assert fake.closed and (out / "manifest.json").is_file()
    assert not (out / "checksums.sha256").exists()
    assert not (tmp_path / ".data.collecting").exists()
    write_checksums(out)
    assert verify_checksums(out) == []


class FakeVectorRope:
    action_dim = 4
    action_low = np.full(4, -1.0)
    action_high = np.full(4, 1.0)

    def __init__(self, num_envs=2):
        self.num_envs = num_envs
        self.steps = 0
        self.scene_config = FakeRope().scene_config
        self.closed = False

    def close(self):
        self.closed = True

    def sample_random_start_state(self, seeds):
        return np.stack([np.full(84, seed % 100, np.float32) for seed in seeds])

    def reset(self, seeds, states):
        self.current = states.copy()
        return self._obs(), self.current.copy()

    def _obs(self):
        return {
            "visual": np.broadcast_to(
                self.current[:, :1, None, None].astype(np.uint8), (self.num_envs, 16, 16, 3)
            ).copy(),
            "proprio": np.zeros((self.num_envs, 1), np.float32),
        }

    def sample_random_action(self, seeds, states):
        return np.stack(
            [np.random.default_rng(seed).uniform(-1, 1, 4).astype(np.float32) for seed in seeds]
        )

    def step(self, actions):
        assert actions.shape == (self.num_envs, 1, 4)
        self.steps += 1
        self.current += actions[:, 0, :1]
        return {k: v[:, None] for k, v in self._obs().items()}, self.current[:, None].copy()


def test_vector_collection_preserves_episode_order_and_outgoing_actions():
    env: Any = FakeVectorRope()
    episodes = list(collector._collect_episodes(env, [42, 43, 44], pushes=3))
    assert len(episodes) == 3 and env.steps == 6
    for seed, ep in zip([42, 43, 44], episodes, strict=True):
        assert ep.states.shape == (4, 84)
        torch.testing.assert_close(ep.states[1:, 0] - ep.states[:-1, 0], ep.actions[:-1, 0])
        assert not ep.actions[-1].any()
        start = np.random.SeedSequence(seed).spawn(2)[0].generate_state(1)[0]
        assert ep.states[0, 0] == start % 100
        assert ep.frames[:, 0, 0, 0].tolist() == ep.states[:, 0].to(torch.uint8).tolist()


def test_vector_collection_rejects_invalid_action():
    env: Any = FakeVectorRope()
    env.sample_random_action = lambda seeds, states: np.full((2, 4), np.inf)
    with pytest.raises(ValueError, match="invalid push"):
        list(collector._collect_episodes(env, [42, 43], pushes=1))


def test_vector_collect_publishes_only_requested_seeds(fake, tmp_path, monkeypatch, video_runtime):
    monkeypatch.setattr(collector, "RopeVectorAgentEnv", FakeVectorRope)
    out = tmp_path / "data"
    collector.collect(out, episodes=7, pushes=2, seed=42, num_envs=4)
    from jepa_agent.data.lerobot import LeRobotV3Reader

    train, val = (LeRobotV3Reader(out / split) for split in ("train", "val"))
    assert (train.num_episodes, val.num_episodes) == (6, 1)
    sources = train.sidecar["source_manifest"]["sources"]
    seeds = [s for source in sources for s in source["episode_seeds"]]
    assert sorted(seeds) == list(range(42, 49))
    assert train.valid_counts == [3] * 6
