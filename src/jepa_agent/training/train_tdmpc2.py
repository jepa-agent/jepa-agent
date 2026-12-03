"""TD-MPC2 training: offline, goal-conditioned, from trajectory datasets.

The update is the TD-MPC2 objective (Hansen et al., ICLR 2024) — latent
consistency, reward and TD-value discrete regression with an EMA target Q
ensemble, and a policy prior maximizing scale-normalized Q with an entropy
bonus — applied offline to horizon windows sliced from the same trajectory
datasets the other world models train on.

Goals are hindsight-relabeled: each window gets a future frame of its own
trajectory as the goal, and per-step rewards come from the env's success
criterion against that goal state (``reward: sparse``, via ``evaluate``)
or from a z-scored state distance (``reward: shaped``). Windows never cross
episode ends, and there are no terminal flags — TD targets always bootstrap.

Single-process trainer; the run directory conventions (``checkpoints/``,
resume from ``model_latest.pt``, config-driven wandb) match
:class:`~jepa_agent.training.train_jepa_wm.Trainer`. Checkpoints carry
``kind="tdmpc2"``.
"""

import logging
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset
from tqdm import tqdm

from jepa_agent.data.stats import require_stats_source, stats_of
from jepa_agent.data.traj_dataset import read_episode_window
from jepa_agent.data.visual_obs import require_frames
from jepa_agent.helpers import move_to_device, seed_everything
from jepa_agent.logging import MetricAccumulator, init_wandb
from jepa_agent.models.checkpoint import LATEST_CKPT, load_checkpoint, save_checkpoint
from jepa_agent.models.tdmpc2 import TDMPC2, build_tdmpc2, soft_ce

log = logging.getLogger(__name__)


# -- rewards -------------------------------------------------------------------


class SparseReward:
    def __init__(self, env_name: str, env_kwargs: dict[str, Any]) -> None:
        self.env_name = env_name
        self.env_kwargs = env_kwargs
        self.env: Any = None  # built lazily, once per dataloader worker

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "env": None}

    def __call__(self, states: torch.Tensor, goal_state: torch.Tensor) -> torch.Tensor:
        if self.env is None:
            from jepa_agent.envs.registration import make_env

            self.env = make_env(self.env_name, **self.env_kwargs)
        goal = goal_state.numpy()
        return torch.tensor(
            [float(self.env.evaluate(s, goal).success) for s in states.numpy()],
            dtype=torch.float32,
        )


def shaped_reward(
    states: torch.Tensor, goal_state: torch.Tensor, *, std: torch.Tensor
) -> torch.Tensor:
    diff = (states - goal_state) / std
    # States can be float64; discrete regression targets need float32.
    return (-diff.pow(2).mean(dim=-1).sqrt()).float()


def make_reward_fn(
    kind: str,
    env_name: str,
    state_mean: torch.Tensor,
    state_std: torch.Tensor,
    env_kwargs: dict[str, Any] | None = None,
):
    """``(states (H, S) raw, goal_state (S,) raw) -> rewards (H,)``.

    - ``sparse``: the env's own success criterion (``evaluate``), 1.0 at
      states that satisfy the goal — the same predicate evaluation uses.
    - ``shaped``: negative z-scored L2 state distance (per-dim RMS).
    """
    if kind == "sparse":
        return SparseReward(env_name, env_kwargs or {})
    if kind == "shaped":
        return partial(shaped_reward, std=state_std.clamp(min=1e-6))
    raise ValueError(f"Unknown reward {kind!r}; expected 'sparse' or 'shaped'")


# -- data ------------------------------------------------------------------------


class HindsightSlicerDataset(Dataset):
    """Horizon windows with hindsight goals: ``(obs (H+1 frames, fs stride),
    actions (H, fs_action_dim), goal_obs (1 frame), rewards (H,))``.

    Every window of a trajectory appears once; its goal frame is sampled at
    construction from the window's own future (up to ``goal_future_env_steps``
    past the window end, clipped to the episode) using the global numpy RNG —
    seed before constructing, like every dataset in this repo.
    """

    def __init__(
        self,
        dataset: Any,  # a TrajDataset (get_seq_length + frame access)
        horizon: int,
        frameskip: int,
        reward_fn,
        goal_future_env_steps: int = 100,
    ) -> None:
        self.dataset = dataset
        self.horizon = horizon
        self.frameskip = frameskip
        self.reward_fn = reward_fn
        window = horizon * frameskip
        slices: list[tuple[int, int, int]] = []
        for i in range(len(dataset)):
            T = int(dataset.get_seq_length(i))
            if window >= T:
                log.warning("Ignored short sequence #%d: len=%d, window=%d", i, T, window)
                continue
            for start in range(T - window):
                lo, hi = start + frameskip, min(T - 1, start + window + goal_future_env_steps)
                goal_idx = int(np.random.randint(lo, hi + 1))  # noqa: NPY002 -- see docstring
                slices.append((i, start, goal_idx))
        order = np.random.permutation(len(slices))  # noqa: NPY002 -- see docstring
        self.slices = [slices[j] for j in order]

        self.action_dim: int = dataset.action_dim * frameskip
        self.proprio_dim: int = dataset.proprio_dim

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        i, start, goal_idx = self.slices[idx]
        end = start + self.horizon * self.frameskip
        frame_idx = list(range(start, end + 1, self.frameskip))
        # one read for the window plus the goal frame; the shared reader maps
        # split indices and picks the dataset's fastest path
        obs_all, act, states_all = read_episode_window(
            self.dataset, i, [*frame_idx, goal_idx], (start, end)
        )
        obs = {k: v[:-1] for k, v in obs_all.items()}
        goal_obs = {k: v[-1:] for k, v in obs_all.items()}
        states, goal_state = states_all[:-1], states_all[-1]
        act = rearrange(act, "(h f) d -> h (f d)", h=self.horizon)
        reward = self.reward_fn(states[1:], goal_state)
        return obs, act, goal_obs, reward


# -- the update -------------------------------------------------------------------


def discount_heuristic(
    num_decisions: int, denom: float = 5.0, low: float = 0.95, high: float = 0.995
) -> float:
    """The reference's episode-length heuristic (``tdmpc2.py:_get_discount``):
    ``clip((L/denom - 1) / (L/denom), low, high)`` for an episode of ``L`` decisions."""
    frac = max(int(num_decisions), 1) / denom
    return float(min(max((frac - 1) / frac, low), high))


def resolve_discount(setting: Any, episode_env_steps: int, frameskip: int) -> float:
    """``training.discount``: a number, or ``auto`` for the heuristic over the
    evaluation budget in frameskip actions (``episode_env_steps // frameskip``)."""
    if isinstance(setting, str):
        if setting != "auto":
            raise ValueError(f"training.discount must be a number or 'auto', got {setting!r}")
        return discount_heuristic(episode_env_steps // max(frameskip, 1))
    return float(setting)


class RunningScale:
    """EMA of the Q-value spread (5th-95th percentile range), used to
    normalize the policy objective."""

    def __init__(self, tau: float = 0.01) -> None:
        self.tau = tau
        self.value = 1.0

    def update(self, q: torch.Tensor) -> None:
        spread = torch.quantile(q.detach().float(), 0.95) - torch.quantile(q.detach().float(), 0.05)
        self.value = (1 - self.tau) * self.value + self.tau * max(spread.item(), 1.0)


class TDMPC2Trainer:
    """Offline epoch loop over hindsight windows; one :meth:`update` per batch."""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        training = cfg.training
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        seed_everything(int(training.seed))

        log.info("Loading dataset ...")
        resume_ckpt = load_checkpoint(LATEST_CKPT) if Path(LATEST_CKPT).exists() else None
        if resume_ckpt is not None:
            require_stats_source(resume_ckpt.norm_stats, cfg.dataset, LATEST_CKPT)
        _slicers, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=1,
            num_pred=0,
            frameskip=cfg.frameskip,
            **(
                {"norm_stats": resume_ckpt.norm_stats}
                if resume_ckpt is not None and resume_ckpt.norm_stats is not None
                else {}
            ),
        )
        require_frames(traj_dsets.values(), "the TD-MPC2 encoder reads frames", features=False)
        self.norm_stats = stats_of(traj_dsets["train"])
        self.horizon = int(training.horizon)
        reward_fn = make_reward_fn(
            training.reward,
            cfg.env.name,
            traj_dsets["train"].state_mean,
            traj_dsets["train"].state_std,
            env_kwargs=(
                OmegaConf.to_container(cfg.env.kwargs, resolve=True)  # type: ignore[arg-type]
                if cfg.env.get("kwargs")
                else {}
            ),
        )
        self.datasets = {
            split: HindsightSlicerDataset(
                traj_dsets[key],
                horizon=self.horizon,
                frameskip=int(cfg.frameskip),
                reward_fn=reward_fn,
                goal_future_env_steps=int(training.goal_future_env_steps),
            )
            for split, key in (("train", "train"), ("valid", "valid"))
        }
        self.action_dim = self.datasets["train"].action_dim
        self.proprio_dim = self.datasets["train"].proprio_dim

        num_workers = int(training.get("num_workers", 0))
        drop_last = bool(training.get("drop_last", False))
        if drop_last and len(self.datasets["train"]) < int(training.batch_size):
            raise ValueError(
                f"drop_last needs at least one full batch: {len(self.datasets['train'])} "
                f"windows < batch_size {training.batch_size}"
            )
        self.dataloaders = {
            split: torch.utils.data.DataLoader(
                dset,
                batch_size=int(training.batch_size),
                shuffle=False,  # windows pre-permuted at construction
                drop_last=drop_last and split == "train",
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
            )
            for split, dset in self.datasets.items()
        }

        model = build_tdmpc2(cfg.model, action_dim=self.action_dim, proprio_dim=self.proprio_dim)

        self.epoch = 0
        wandb_run_id = None
        optim_states = None
        if resume_ckpt is not None:
            ckpt = resume_ckpt
            for name, state_dict in ckpt.state_dicts.items():
                getattr(model, name).load_state_dict(state_dict, strict=True)
            optim_states = ckpt.optim_state_dicts
            self.epoch = int(ckpt.meta.get("epoch", 0))
            wandb_run_id = ckpt.meta.get("wandb_run_id")
            log.info("Resuming from epoch %s: %s", self.epoch, LATEST_CKPT)

        self.model: TDMPC2 = model.to(self.device)
        lr = float(training.lr)
        # the original trains the encoder at a scaled-down lr (enc_lr_scale)
        model_groups: list[dict[str, Any]] = [
            {"params": self.model.encoder.parameters(), "lr": lr * float(training.enc_lr_scale)},
            {"params": self.model.predictor.parameters()},
            {"params": self.model.reward_head.parameters()},
            {"params": self.model.qs.parameters()},
        ]
        self.optimizers: dict[str, torch.optim.Optimizer] = {
            "model": torch.optim.Adam(model_groups, lr=lr),
            "policy": torch.optim.Adam(self.model.policy.parameters(), lr=lr, eps=1e-5),
        }
        for name, state in (optim_states or {}).items():
            if name in self.optimizers:
                self.optimizers[name].load_state_dict(state)

        self.rho = float(training.rho)
        self.discount = resolve_discount(
            training.discount, int(training.get("episode_env_steps", 100)), int(cfg.frameskip)
        )
        log.info("Discount: %.4f (training.discount=%s)", self.discount, training.discount)
        self.consistency_coef = float(training.consistency_coef)
        self.reward_coef = float(training.reward_coef)
        self.value_coef = float(training.value_coef)
        self.entropy_coef = float(training.entropy_coef)
        self.grad_clip = float(training.grad_clip)
        self.total_epochs = int(training.epochs)
        self.save_every_x_epoch = int(training.save_every_x_epoch)
        self.q_scale = RunningScale()
        if resume_ckpt is not None and "q_scale" in resume_ckpt.meta:
            self.q_scale.value = float(resume_ckpt.meta["q_scale"])

        self.wandb_run = init_wandb(
            cfg,
            name=cfg.wandb.get("name"),
            run_id=wandb_run_id,
            config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
        )
        self.metrics = MetricAccumulator()

    # -- one batch --------------------------------------------------------------

    def _losses(
        self,
        obs: dict[str, torch.Tensor],
        act: torch.Tensor,
        goal_obs: dict[str, torch.Tensor],
        reward: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """The TD-MPC2 objective on one batch of windows. Returns (model
        loss, detached latent rollout and goal latent for the policy update,
        logs)."""
        model, h = self.model, self.horizon
        bins = (model.num_bins, model.vmin, model.vmax)

        with torch.no_grad():
            next_z = model.encode({k: v[:, 1:] for k, v in obs.items()}).flatten(2)  # (B, H, L)
        z_goal = model.encode(goal_obs).flatten(2)[:, 0]
        z = model.encode({k: v[:, :1] for k, v in obs.items()}).flatten(2)[:, 0]

        zero = torch.zeros((), device=z.device)
        consistency, reward_loss, value_loss = zero, zero, zero
        zs = [z]
        for t in range(h):
            a_t, r_t = act[:, t], reward[:, t]
            with torch.no_grad():
                pi_next, _ = model.pi(next_z[:, t], z_goal)
                td_target = r_t + self.discount * model.q_value(
                    next_z[:, t], pi_next, z_goal, target=True, reduce="min"
                )
            q_logits = model.q_logits(zs[-1], a_t, z_goal)  # (num_q, B, bins)
            value_loss = (
                value_loss
                + self.rho**t
                * soft_ce(q_logits, td_target.expand(q_logits.shape[0], -1), *bins).mean(0).mean()
            )
            reward_loss = (
                reward_loss
                + self.rho**t * soft_ce(model.reward_logits(zs[-1], a_t, z_goal), r_t, *bins).mean()
            )
            z = model.next(zs[-1], a_t)
            consistency = consistency + self.rho**t * (z - next_z[:, t]).pow(2).mean()
            zs.append(z)

        # per-step averages over the horizon, as in the original
        consistency, reward_loss, value_loss = consistency / h, reward_loss / h, value_loss / h
        loss = (
            self.consistency_coef * consistency
            + self.reward_coef * reward_loss
            + self.value_coef * value_loss
        )
        logs = {
            "consistency_loss": float(consistency.detach()),
            "reward_loss": float(reward_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "loss": float(loss.detach()),
        }
        return loss, torch.stack([x.detach() for x in zs], dim=1), z_goal.detach(), logs

    def _policy_loss(self, zs: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Maximize scale-normalized Q under the prior over the whole imagined
        sequence, with the original's action-dim-scaled entropy bonus; the Q
        spread scale updates once per batch, from the first step's values.

        The Q here is treated as fixed (the caller freezes its parameters for
        the backward, as the original detaches the Q ensemble): the gradient
        shapes the policy, not the value heads."""
        qs, entropies = [], []
        for t in range(zs.shape[1]):
            action, info = self.model.pi(zs[:, t], z_goal)
            qs.append(self.model.q_value(zs[:, t], action, z_goal, reduce="mean"))
            entropies.append(info["scaled_entropy"])
        self.q_scale.update(qs[0])
        loss = torch.zeros((), device=zs.device)
        for t, (q, entropy) in enumerate(zip(qs, entropies, strict=True)):
            loss = (
                loss - self.rho**t * (self.entropy_coef * entropy + q / self.q_scale.value).mean()
            )
        return loss / zs.shape[1]

    def _model_actions(self, act: torch.Tensor) -> torch.Tensor:
        """The window's first ``horizon`` fs actions, on device, in model units
        (divided by the model's ``action_scale``)."""
        return act.to(self.device)[:, : self.horizon] / self.model.action_scale

    def update(self, batch) -> dict[str, float]:
        obs, act, goal_obs, reward = batch
        obs = move_to_device(obs, self.device)
        goal_obs = move_to_device(goal_obs, self.device)
        act, reward = self._model_actions(act), reward.to(self.device)

        self.optimizers["model"].zero_grad()
        self.optimizers["policy"].zero_grad()
        loss, zs, z_goal, logs = self._losses(obs, act, goal_obs, reward)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for group in self.optimizers["model"].param_groups for p in group["params"]],
            self.grad_clip,
        )
        self.optimizers["model"].step()

        # Policy update: maximize scale-normalized Q under the prior. The
        # original scores the action with a detached Q ensemble (``_detach_Qs``)
        # so this step trains only the policy. We freeze the Q parameters for the
        # policy backward: the policy gradient is unchanged (it still flows
        # through the action into Q), but the Q-parameter graph is neither built
        # nor accumulated, matching the original exactly.
        self.optimizers["policy"].zero_grad()
        self.model.qs.requires_grad_(False)
        try:
            pi_loss = self._policy_loss(zs, z_goal)
            pi_loss.backward()
        finally:
            self.model.qs.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), self.grad_clip)
        self.optimizers["policy"].step()

        self.model.soft_update_target()
        logs["pi_loss"] = float(pi_loss.detach())
        return logs

    # -- loop ---------------------------------------------------------------------

    def save_ckpt(self) -> Path:
        meta = {
            "epoch": self.epoch,
            "frameskip": int(self.cfg.frameskip),
            "discount": self.discount,
            "q_scale": self.q_scale.value,
            "wandb_run_id": getattr(self.wandb_run, "id", None),
        }
        path = Path(f"checkpoints/model_{self.epoch}.pt")
        for target in (path, Path(LATEST_CKPT)):
            save_checkpoint(
                target,
                self.model,
                config=self.cfg.model,
                action_dim=self.action_dim,
                proprio_dim=self.proprio_dim,
                optimizers=self.optimizers,
                meta=meta,
                kind="tdmpc2",
                norm_stats=self.norm_stats,
            )
        log.info("Saved checkpoint to %s", path)
        return path

    def run(self) -> None:
        init_epoch = self.epoch + 1
        for epoch in range(init_epoch, self.total_epochs + 1):
            self.epoch = epoch
            self.model.train()
            for batch in tqdm(self.dataloaders["train"], desc=f"Epoch {epoch} Train"):
                logs = self.update(batch)
                self.metrics.update({f"train_{k}": [v] for k, v in logs.items()})

            self.model.eval()
            for batch in tqdm(self.dataloaders["valid"], desc=f"Epoch {epoch} Valid"):
                obs, act, goal_obs, reward = batch
                with torch.no_grad():
                    _, _, _, logs = self._losses(
                        move_to_device(obs, self.device),
                        self._model_actions(act),
                        move_to_device(goal_obs, self.device),
                        reward.to(self.device),
                    )
                self.metrics.update({f"val_{k}": [v] for k, v in logs.items()})

            epoch_log = {**self.metrics.flush(), "epoch": epoch}
            log.info(
                "Epoch %s  train loss: %.4f  val loss: %.4f",
                epoch,
                epoch_log.get("train_loss", float("nan")),
                epoch_log.get("val_loss", float("nan")),
            )
            self.wandb_run.log(epoch_log)
            if epoch % self.save_every_x_epoch == 0:
                self.save_ckpt()


def run_training(cfg: DictConfig) -> None:
    TDMPC2Trainer(cfg).run()
