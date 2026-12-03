"""TD-MPC2 training: hindsight windows, reward functions, and the trainer
loop end to end on synthetic trajectories."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from training_helpers import SyntheticTrajDataset64  # noqa: E402

from jepa_agent.data.traj_dataset import split_traj_datasets  # noqa: E402
from jepa_agent.envs.core import EvalResult  # noqa: E402
from jepa_agent.training.train_tdmpc2 import (  # noqa: E402
    HindsightSlicerDataset,
    TDMPC2Trainer,
    make_reward_fn,
)

HORIZON, FRAMESKIP = 2, 2


def shaped_fn(states, goal_state):
    return -(states - goal_state).pow(2).mean(dim=-1).sqrt()


def make_slicer(**overrides):
    kwargs: dict = dict(
        dataset=SyntheticTrajDataset64(n_traj=2, traj_len=12),
        horizon=HORIZON,
        frameskip=FRAMESKIP,
        reward_fn=shaped_fn,
        goal_future_env_steps=4,
    )
    kwargs.update(overrides)
    return HindsightSlicerDataset(**kwargs)


def test_hindsight_slicer_shapes_and_goals():
    np.random.seed(0)  # noqa: NPY002 -- slicer draws from the global RNG
    dset = make_slicer()
    # every start with a full window: 2 trajs x (12 - 4) windows
    assert len(dset) == 2 * (12 - HORIZON * FRAMESKIP)
    obs, act, goal_obs, reward = dset[0]
    assert obs["visual"].shape == (HORIZON + 1, 3, 64, 64)
    assert obs["proprio"].shape == (HORIZON + 1, 2)
    assert act.shape == (HORIZON, 2 * FRAMESKIP)
    assert goal_obs["visual"].shape == (1, 3, 64, 64)
    assert reward.shape == (HORIZON,)
    # goals lie in the window's future, within the episode
    for _i, start, goal_idx in dset.slices:
        assert start + FRAMESKIP <= goal_idx <= 11
        assert goal_idx <= start + HORIZON * FRAMESKIP + 4


class EpisodeCodedFastPathDataset(SyntheticTrajDataset64):
    """Fast-path storage (``load_visual_frames`` + ``proprios``) whose frames
    hold the episode id, so a window reveals which parent episode it read."""

    def __init__(self, n_traj: int = 6, traj_len: int = 12):
        super().__init__(n_traj=n_traj, traj_len=traj_len)
        ids = torch.arange(n_traj, dtype=torch.float32)
        self.obses = ids[:, None, None, None, None].expand(-1, traj_len, 3, 64, 64).clone()
        self.proprios = self.states

    def load_visual_frames(self, episode_idx, frame_indices):
        return self.obses[episode_idx, list(frame_indices)]


def test_hindsight_slicer_reads_its_own_split_episodes():
    # Regression (#33 review): the fast path read parent episodes
    # 0..len(subset)-1 through TrajSubset's attribute passthrough, so a split
    # trained on the wrong episodes and val overlapped train.
    np.random.seed(0)  # noqa: NPY002 -- slicer draws from the global RNG
    train, val = split_traj_datasets(EpisodeCodedFastPathDataset(), 0.5, random_seed=42)
    for subset in (train, val):
        slicer = make_slicer(dataset=subset)
        seen = {int(slicer[k][0]["visual"][0, 0, 0, 0].item()) for k in range(len(slicer))}
        assert seen == {int(i) for i in subset.indices}


def test_hindsight_reward_matches_states():
    np.random.seed(0)  # noqa: NPY002 -- slicer draws from the global RNG
    dset = make_slicer()
    i, start, goal_idx = dset.slices[0]
    _, _, _, reward = dset[0]
    raw = dset.dataset.states[i]
    frame_idx = list(range(start, start + HORIZON * FRAMESKIP + 1, FRAMESKIP))
    expected = shaped_fn(raw[frame_idx][1:], raw[goal_idx])
    assert torch.allclose(reward, expected)


def test_sparse_reward_uses_the_env_criterion(monkeypatch):
    class StubEnv:
        def evaluate(self, cur_state, goal_state):
            return EvalResult(
                success=bool(np.linalg.norm(goal_state - cur_state) < 0.5), metrics={}
            )

    import jepa_agent.envs.registration as registration

    monkeypatch.setattr(registration, "make_env", lambda name: StubEnv())
    fn = make_reward_fn("sparse", "anyenv", torch.zeros(2), torch.ones(2))
    states = torch.tensor([[0.0, 0.0], [3.0, 0.0]])
    goal = torch.tensor([0.1, 0.0])
    assert fn(states, goal).tolist() == [1.0, 0.0]


def test_shaped_reward_is_float32_for_float64_states():
    fn = make_reward_fn("shaped", "anyenv", torch.zeros(2), torch.ones(2, dtype=torch.float64))
    r = fn(torch.ones(3, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64))
    assert r.dtype == torch.float32


def test_shaped_reward_is_negative_scaled_distance():
    fn = make_reward_fn("shaped", "anyenv", torch.zeros(2), 2 * torch.ones(2))
    states = torch.tensor([[2.0, 2.0]])
    goal = torch.tensor([0.0, 0.0])
    assert torch.allclose(fn(states, goal), torch.tensor([-1.0]))


def make_cfg():
    return OmegaConf.create(
        {
            "frameskip": FRAMESKIP,
            "env": {"name": "dummy"},
            "wandb": {"mode": "disabled"},
            "dataset": {
                "_target_": "training_helpers.load_synthetic_dataset64",
                "n_traj": 2,
                "traj_len": 12,
            },
            "model": {
                "image_size": 64,
                "latent_dim": 16,
                "mlp_dim": 24,
                "num_bins": 11,
                "vmin": -5.0,
                "vmax": 5.0,
                "num_q": 3,
                "encoder": {
                    "_target_": "jepa_agent.models.tdmpc2.TDMPC2Encoder",
                    "enc_dim": 24,
                    "trunk": {
                        "_target_": "jepa_agent.models.tdmpc2.ConvTrunk",
                        "image_size": 64,
                        "num_channels": 8,
                    },
                },
                "predictor": {
                    "_target_": "jepa_agent.models.predictors.MLPPredictor",
                    "mlp_dim": 24,
                    "out_act": {"_target_": "jepa_agent.models.tdmpc2.SimNorm", "dim": 8},
                },
            },
            "training": {
                "seed": 0,
                "batch_size": 4,
                "epochs": 1,
                "save_every_x_epoch": 1,
                "num_workers": 0,
                "horizon": HORIZON,
                "reward": "shaped",
                "goal_future_env_steps": 4,
                "lr": 1e-3,
                "enc_lr_scale": 0.3,
                "rho": 0.5,
                "discount": 0.9,
                "consistency_coef": 20.0,
                "reward_coef": 0.1,
                "value_coef": 0.1,
                "entropy_coef": 1e-4,
                "grad_clip": 20.0,
            },
        }
    )


def test_trainer_end_to_end(tmp_path, monkeypatch):
    """One epoch on synthetic data: losses finite, weights and EMA targets
    move, and the checkpoint reloads as a TDMPC2 of kind 'tdmpc2'."""
    monkeypatch.chdir(tmp_path)
    trainer = TDMPC2Trainer(make_cfg())
    enc_before = [p.detach().clone() for p in trainer.model.encoder.parameters()]
    pi_before = [p.detach().clone() for p in trainer.model.policy.parameters()]
    tq_before = [p.detach().clone() for p in trainer.model.target_qs.parameters()]

    trainer.run()

    assert trainer.epoch == 1
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.model.encoder.parameters(), enc_before, strict=True)
    )
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.model.policy.parameters(), pi_before, strict=True)
    )
    assert any(
        not torch.equal(p, b)
        for p, b in zip(trainer.model.target_qs.parameters(), tq_before, strict=True)
    )

    from jepa_agent.models.checkpoint import load_model
    from jepa_agent.models.tdmpc2 import TDMPC2

    model, ckpt = load_model(tmp_path / "checkpoints" / "model_latest.pt")
    assert ckpt.kind == "tdmpc2"
    assert isinstance(model, TDMPC2)
    assert ckpt.meta["frameskip"] == FRAMESKIP
    for p, q in zip(trainer.model.parameters(), model.parameters(), strict=True):
        assert torch.equal(p.cpu(), q)


def test_update_returns_finite_losses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = TDMPC2Trainer(make_cfg())
    batch = next(iter(trainer.dataloaders["train"]))
    logs = trainer.update(batch)
    assert set(logs) == {"consistency_loss", "reward_loss", "value_loss", "loss", "pi_loss"}
    assert all(np.isfinite(v) for v in logs.values())


def test_policy_update_restores_q_requires_grad(tmp_path, monkeypatch):
    """The policy step freezes the Q parameters for its backward (mirroring the
    original's detached Q ensemble) and restores them, so the model step keeps
    training the Q heads and no policy gradient leaks into them."""
    monkeypatch.chdir(tmp_path)
    trainer = TDMPC2Trainer(make_cfg())
    batch = next(iter(trainer.dataloaders["train"]))
    trainer.update(batch)
    assert all(p.requires_grad for p in trainer.model.qs.parameters())


class _IndexDataset:
    """states[t] == t == every pixel of frame t, so a window reveals which frames it read."""

    def __init__(self, n_traj: int = 2, traj_len: int = 12):
        self.n_traj, self.traj_len = n_traj, traj_len
        self.action_dim, self.proprio_dim = 2, 1

    def __len__(self):
        return self.n_traj

    def get_seq_length(self, i):
        return self.traj_len

    def __getitem__(self, i):
        t = torch.arange(self.traj_len, dtype=torch.float32)
        obs = {"visual": t.view(-1, 1, 1, 1).expand(-1, 3, 4, 4).clone(), "proprio": t[:, None]}
        return obs, torch.zeros(self.traj_len, 2), t[:, None], {}


def test_hindsight_reward_t_pairs_action_t_with_the_state_after_it():
    """reward[t] is the env's verdict on the state *after* action t (frame t+1 of the
    window) against the sampled goal frame, and the goal frame is the sampled index."""
    np.random.seed(0)  # noqa: NPY002 -- slicer draws from the global RNG
    frameskip, horizon = 2, 3
    dset = HindsightSlicerDataset(
        _IndexDataset(),
        horizon=horizon,
        frameskip=frameskip,
        reward_fn=lambda states, goal: (states[:, 0] == goal[0]).float(),
        goal_future_env_steps=4,
    )
    assert len(dset) > 0
    for k in range(len(dset)):
        _i, start, goal = dset.slices[k]
        obs, act, goal_obs, reward = dset[k]
        frames = [start + t * frameskip for t in range(horizon + 1)]
        assert obs["proprio"][:, 0].tolist() == frames
        assert goal_obs["proprio"][0, 0].item() == goal
        expected = torch.tensor([float(frames[t + 1] == goal) for t in range(horizon)])
        assert torch.equal(reward, expected)
        assert act.shape == (horizon, 2 * frameskip)


def test_discount_heuristic_matches_the_original():
    from jepa_agent.training.train_tdmpc2 import discount_heuristic, resolve_discount

    assert discount_heuristic(20) == 0.95  # 100 env steps at frameskip 5
    assert discount_heuristic(100) == 0.95  # 100 env steps at frameskip 1
    assert abs(discount_heuristic(500) - 0.99) < 1e-9
    assert discount_heuristic(100000) == 0.995
    assert resolve_discount("auto", 100, 1) == 0.95
    assert resolve_discount(0.9, 100, 1) == 0.9
    with pytest.raises(ValueError, match="auto"):
        resolve_discount("later", 100, 1)


def test_trainer_feeds_the_model_scaled_actions(tmp_path, monkeypatch):
    """With action_scale the losses see fs actions / scale; the checkpoint records the discount."""
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg()
    cfg.model.action_bound, cfg.model.action_scale = 1.0, 2.0
    cfg.training.discount = "auto"
    trainer = TDMPC2Trainer(cfg)
    assert trainer.discount == 0.95
    seen = {}
    original = trainer._losses

    def spy(obs, act, goal_obs, reward):
        seen["act"] = act.detach().clone()
        return original(obs, act, goal_obs, reward)

    monkeypatch.setattr(trainer, "_losses", spy)
    obs, act, goal_obs, reward = next(iter(trainer.dataloaders["train"]))
    trainer.update((obs, act, goal_obs, reward))
    assert torch.allclose(seen["act"], act[:, :HORIZON].to(seen["act"].device) / 2.0)
    path = trainer.save_ckpt()
    from jepa_agent.models.checkpoint import load_checkpoint

    assert load_checkpoint(path).meta["discount"] == 0.95


def test_drop_last_drops_the_short_train_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg()
    cfg.training.batch_size = 3
    kept = TDMPC2Trainer(cfg).dataloaders
    cfg.training.drop_last = True
    dropped = TDMPC2Trainer(cfg).dataloaders
    n = sum(len(batch[1]) for batch in kept["train"])  # windows in the train split
    assert n % 3 != 0  # the fixture has a short last batch to drop
    assert (len(kept["train"]), len(dropped["train"])) == (n // 3 + 1, n // 3)
    assert len(dropped["valid"]) == len(kept["valid"])
    cfg.training.batch_size = n + 1
    with pytest.raises(ValueError, match="drop_last needs at least one full batch"):
        TDMPC2Trainer(cfg)


@pytest.mark.parametrize("completed", [0, 1, 3, 4])
def test_run_stops_at_total_epoch_budget(tmp_path, monkeypatch, completed):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg()
    cfg.training.epochs = 3
    trainer = TDMPC2Trainer(cfg)
    trainer.epoch = completed
    trainer.dataloaders = {split: torch.utils.data.DataLoader([]) for split in ("train", "valid")}
    saved = []
    monkeypatch.setattr(trainer, "save_ckpt", lambda: saved.append(trainer.epoch))
    trainer.run()
    assert saved == list(range(completed + 1, 4))
    assert trainer.epoch == max(completed, 3)


def test_q_scale_checkpoint_resume_and_legacy_default(tmp_path, monkeypatch):
    from jepa_agent.models.checkpoint import LATEST_CKPT

    monkeypatch.chdir(tmp_path)
    trainer = TDMPC2Trainer(make_cfg())
    trainer.q_scale.update(torch.tensor([0.0, 1000.0]))
    trainer.save_ckpt()
    assert TDMPC2Trainer(make_cfg()).q_scale.value == trainer.q_scale.value != 1.0
    payload = torch.load(LATEST_CKPT, weights_only=True)
    del payload["meta"]["q_scale"]
    torch.save(payload, LATEST_CKPT)
    assert TDMPC2Trainer(make_cfg()).q_scale.value == 1.0


def test_trainer_sparse_reward_uses_resolved_env_kwargs(tmp_path, monkeypatch):
    import jepa_agent.envs.registration as registration

    seen = []

    class RadiusEnv:
        def __init__(self, name, success_radius=0.5):
            seen.append((name, success_radius))
            self.radius = success_radius

        def evaluate(self, state, goal):
            return EvalResult(success=bool(np.linalg.norm(state - goal) < self.radius), metrics={})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(registration, "make_env", RadiusEnv)
    cfg = make_cfg()
    cfg.training.reward = "sparse"
    cfg.env.kwargs = {"success_radius": "${frameskip}"}
    trainer = TDMPC2Trainer(cfg)
    for dataset in trainer.datasets.values():
        rewards = dataset.reward_fn(torch.tensor([[1.5, 0.0], [3.0, 0.0]]), torch.zeros(2))
        assert rewards.tolist() == [1.0, 0.0]
    assert seen == [("dummy", FRAMESKIP)]


@pytest.mark.parametrize("kind", ["sparse", "shaped"])
def test_reward_dataset_is_picklable_for_spawn(kind, monkeypatch):
    import pickle

    import jepa_agent.envs.registration as registration

    class StubEnv:
        def evaluate(self, state, goal):
            return EvalResult(success=bool(np.linalg.norm(state - goal) < 0.5), metrics={})

    monkeypatch.setattr(registration, "make_env", lambda name, **kwargs: StubEnv())
    dataset = make_slicer(reward_fn=make_reward_fn(kind, "dummy", torch.zeros(2), torch.ones(2)))
    expected = dataset[0][-1]  # builds the sparse reward's env before pickling
    restored = pickle.loads(pickle.dumps(dataset))
    assert torch.equal(restored[0][-1], expected)
