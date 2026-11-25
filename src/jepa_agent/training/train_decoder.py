"""Decoder probe: fit a pixel decoder head on the frozen latents of a trained model.

Works on any :class:`~jepa_agent.models.base.WorldModel` checkpoint (a JEPA
world model, TD-MPC2): the model is loaded through
:func:`~jepa_agent.models.checkpoint.load_model`, frozen, and given a
``decoder`` head — a ``model/head`` recipe sized by the shared head factory
from the visual encoder's token width. The head is fitted by pixel
reconstruction through the objective's
:class:`~jepa_agent.models.objectives.ReconMSE` terms on detached latents:
``recon_mse`` decodes the encoder latents of every frame; ``pred_recon_mse``
decodes the model's own ``rollout`` of the window's last ``training.horizon``
frames (weight 0 by default: monitored, not trained on). Training on
predictions makes decoded imagination look better and less honest — the head
learns to compensate for prediction error — so the default probe reads encoder
latents only, and the weights used travel in the checkpoint meta.

The probe cannot change the representation or the planner: a decoder checkpoint
plans exactly like the checkpoint it was fitted on. Output: a checkpoint of the
same kind in the run's ``checkpoints/`` with the ``heads`` component and a
``heads.decoder`` node (``trainable: false`` — inference only, read by no
objective term) added to the stored model config, so ``load_model`` rebuilds it
with the decoder attached and evaluators can run ``decode_for_viz=true``.

Run-directory conventions (``checkpoints/``, resume from ``model_latest.pt``,
``training.epochs`` as the total budget, config-driven wandb) follow
:class:`~jepa_agent.training.train_jepa_wm.Trainer`.
"""

import logging
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from jepa_agent.data.feature_cache import check_feature_caches
from jepa_agent.data.stats import require_stats_source, stats_of
from jepa_agent.data.visual_obs import require_frames
from jepa_agent.helpers import move_to_device, seed_everything
from jepa_agent.logging import MetricAccumulator, init_wandb
from jepa_agent.models.base import Encoder, Modality, WorldModel
from jepa_agent.models.build import build_head
from jepa_agent.models.checkpoint import LATEST_CKPT, load_checkpoint, load_model, save_checkpoint
from jepa_agent.models.objectives.base import LossContext, Objective
from jepa_agent.training.evals import plot_samples

log = logging.getLogger(__name__)

DECODER = "decoder"


def _visual_encoder(model: WorldModel) -> Encoder:
    """The encoder whose tokens the decoder reads, and whose ``emb_dim`` sizes it.

    A fused JEPA encoder keeps its visual backbone under ``visual``; a single-stream
    encoder (TD-MPC2) is the visual encoder itself.
    """
    visual = getattr(model.encoder, "visual", model.encoder)
    if not isinstance(visual, Encoder) or not isinstance(getattr(visual, "emb_dim", None), int):
        raise TypeError(f"{type(visual).__name__} declares no integer emb_dim to size a decoder")
    return visual


class DecoderProbeTrainer:
    """Epoch loop over ``num_hist + horizon``-frame windows: encode and roll out
    (frozen, no grad), decode, score the reconstruction terms; only the head steps."""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        training = cfg.training
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        seed_everything(int(training.seed))

        model, ckpt = load_model(cfg.ckpt_path, device=self.device)
        self.frameskip = int(cfg.frameskip or ckpt.meta.get("frameskip") or 0)
        if not self.frameskip:
            raise ValueError("frameskip not in checkpoint meta; pass frameskip=<int> explicitly")
        self.action_dim, self.proprio_dim = ckpt.action_dim, ckpt.proprio_dim
        self.kind = ckpt.kind
        self.num_hist = int(model.num_hist)
        self.horizon = int(training.horizon)

        if not cfg.get(DECODER) or "_target_" not in cfg.decoder:
            raise ValueError("the probe needs a decoder head: model/head@decoder=<recipe>")
        # built on the CPU; the loaded model is already on self.device
        visual = _visual_encoder(model)
        head = build_head(
            cfg.decoder, emb_dim=visual.emb_dim, encoder_cfg=ckpt.config.encoder, visual=visual
        ).to(self.device)
        if DECODER in model.heads:
            log.info("Replacing the checkpoint's decoder head with a fresh %s", type(head).__name__)
        model.heads[DECODER] = head
        model.requires_grad_(False)
        head.requires_grad_(True)
        model.eval()  # frozen model: deterministic latents, no augmentation or dropout
        self.model = model
        self.head = head

        # the model config the probe checkpoint stores: the base config plus the head,
        # inference-only (trainable: false) so no objective term has to read it
        head_node = OmegaConf.merge(cfg.decoder, {"trainable": False})
        model_cfg = OmegaConf.merge(ckpt.config, {"heads": {DECODER: head_node}})
        assert isinstance(model_cfg, DictConfig)
        self.model_cfg = model_cfg

        objective = hydra.utils.instantiate(cfg.objective, _convert_="all")
        assert isinstance(objective, Objective)
        for name, term in objective.terms():
            if term.head != DECODER:
                raise ValueError(
                    f"probe term {name!r} reads head {term.head!r}; the probe fits {DECODER!r} only"
                )
        self.objective = objective

        log.info("Loading dataset ...")
        # the probe sees data scaled as the base checkpoint's training data was; a
        # resumed probe, as its own checkpoint recorded (the same unless the base
        # predates recorded statistics)
        resume = load_checkpoint(LATEST_CKPT) if Path(LATEST_CKPT).exists() else None
        norm_stats = ckpt.norm_stats
        if resume is not None and resume.norm_stats is not None:
            norm_stats = resume.norm_stats
        require_stats_source(norm_stats, cfg.dataset, str(cfg.ckpt_path))
        slicers, trajs = hydra.utils.call(
            cfg.dataset,
            num_hist=self.num_hist,
            num_pred=self.horizon,
            frameskip=self.frameskip,
            **({"norm_stats": norm_stats} if norm_stats is not None else {}),
        )
        require_frames(trajs.values(), "the decoder probe reconstructs frames")
        check_feature_caches(trajs.values(), cfg, self.model.encoder)  # vs the checkpoint
        self.norm_stats = stats_of(trajs["train"])
        num_workers = int(training.get("num_workers", 0))
        drop_last = bool(training.get("drop_last", False))
        if drop_last and len(slicers["train"]) < int(training.batch_size):
            raise ValueError(
                f"drop_last needs at least one full batch: {len(slicers['train'])} "
                f"windows < batch_size {training.batch_size}"
            )
        self.dataloaders = {
            split: torch.utils.data.DataLoader(
                slicers[split],
                batch_size=int(training.batch_size),
                shuffle=False,  # already shuffled in TrajSlicerDataset
                drop_last=drop_last and split == "train",
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
            )
            for split in ("train", "valid")
        }

        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=float(training.lr))
        self.epoch = 0
        wandb_run_id = None
        if resume is not None:
            self.model.heads.load_state_dict(resume.state_dicts["heads"], strict=True)
            if resume.optim_state_dicts and DECODER in resume.optim_state_dicts:
                self.optimizer.load_state_dict(resume.optim_state_dicts[DECODER])
            self.epoch = int(resume.meta.get("epoch", 0))
            wandb_run_id = resume.meta.get("wandb_run_id")
            log.info("Resuming decoder fit from epoch %s: %s", self.epoch, LATEST_CKPT)
        self.total_epochs = int(training.epochs)
        self.save_every_x_epoch = int(training.save_every_x_epoch)
        self.num_plot_samples = int(training.get("num_plot_samples", 2))
        self.wandb_run = init_wandb(
            cfg,
            name=cfg.wandb.get("name"),
            run_id=wandb_run_id,
            config=cast("dict[str, Any]", OmegaConf.to_container(cfg, resolve=True)),
        )
        self.metrics = MetricAccumulator()

    # -- one batch --------------------------------------------------------------

    @torch.no_grad()
    def _latents(
        self, obs: dict[str, torch.Tensor], act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder latents of every frame, and the model's own rollout of the last
        ``horizon`` frames from the ``num_hist`` seed frames (both detached)."""
        n = self.num_hist
        z = self.model.encode(obs)
        seed = {k: v[:, :n] for k, v in obs.items()}
        z_pred = self.model.rollout(seed, act[:, : n + self.horizon - 1])[:, n:]
        return z, z_pred

    def _loss(self, obs: dict[str, torch.Tensor], act: torch.Tensor) -> dict[str, torch.Tensor]:
        """The objective's terms on one window batch, plus their weighted ``loss``."""
        z, z_pred = self._latents(obs, act)
        ctx = LossContext(
            obs=obs,
            act=act,
            z=z,
            z_pred=z_pred,
            z_tgt=z[:, self.num_hist :],
            heads=dict(self.model.heads.items()),
            split=self.model.encoder.split,
        )
        return self.objective(ctx)

    @torch.no_grad()
    def _plot(self, obs: dict[str, torch.Tensor], act: torch.Tensor) -> None:
        """Ground truth / decoded predictions / decoded reconstructions of the first
        validation batch."""
        z, z_pred = self._latents(obs, act)
        plot_samples(
            obs[Modality.VISUAL],
            self.model.decode(z_pred),
            self.model.decode(z),
            num_pred=self.num_hist,  # the leading frames without a prediction
            out_path=f"valid/valid_e{self.epoch:05d}.png",
            num_samples=self.num_plot_samples,
        )

    # -- loop ---------------------------------------------------------------------

    def save_ckpt(self) -> Path:
        meta = {
            "epoch": self.epoch,
            "frameskip": self.frameskip,
            "base_ckpt": str(self.cfg.ckpt_path),
            "probe_horizon": self.horizon,
            "probe_weights": {name: term.weight for name, term in self.objective.terms()},
            "wandb_run_id": getattr(self.wandb_run, "id", None),
        }
        path = Path(f"checkpoints/model_{self.epoch}.pt")
        for target in (path, Path(LATEST_CKPT)):
            save_checkpoint(
                target,
                self.model,
                config=self.model_cfg,
                action_dim=self.action_dim,
                proprio_dim=self.proprio_dim,
                optimizers={DECODER: self.optimizer},
                meta=meta,
                kind=self.kind,
                norm_stats=self.norm_stats,
            )
        log.info("Saved checkpoint to %s", path)
        return path

    def run(self) -> None:
        # training.epochs is the total budget: a resumed run completes it
        for epoch in range(self.epoch + 1, self.total_epochs + 1):
            self.epoch = epoch
            self.head.train()
            for obs, act, _state in tqdm(self.dataloaders["train"], desc=f"Epoch {epoch} Decoder"):
                obs, act = move_to_device(obs, self.device), act.to(self.device)
                logs = self._loss(obs, act)
                self.optimizer.zero_grad()
                logs["loss"].backward()
                self.optimizer.step()
                self.metrics.update({f"train_{k}": [float(v.detach())] for k, v in logs.items()})

            self.head.eval()
            with torch.no_grad():
                for i, (obs, act, _state) in enumerate(
                    tqdm(self.dataloaders["valid"], desc=f"Epoch {epoch} Valid")
                ):
                    obs, act = move_to_device(obs, self.device), act.to(self.device)
                    logs = self._loss(obs, act)
                    self.metrics.update({f"val_{k}": [float(v)] for k, v in logs.items()})
                    if i == 0:
                        self._plot(obs, act)

            epoch_log = {**self.metrics.flush(), "epoch": epoch}
            log.info(
                "Epoch %s  train loss: %.5f  val loss: %.5f",
                epoch,
                epoch_log.get("train_loss", float("nan")),
                epoch_log.get("val_loss", float("nan")),
            )
            self.wandb_run.log(epoch_log)
            if epoch % self.save_every_x_epoch == 0:
                self.save_ckpt()


def run_training(cfg: DictConfig) -> None:
    DecoderProbeTrainer(cfg).run()
