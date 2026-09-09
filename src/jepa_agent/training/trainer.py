"""World-model trainer: epoch loop, per-component optimizer gating, checkpointing.

A thin orchestration layer — model composition lives in
:func:`~jepa_agent.models.build.build_jepa_wm`, loss math in the model and
:mod:`jepa_agent.training.losses`, and checkpoints in :mod:`jepa_agent.models.checkpoint`.
This module also owns the training-adjacent utilities: the per-component
optimizers, the epoch metric accumulator, and config-driven wandb setup.

Multi-GPU runs go through ``accelerate launch``; this class never touches SLURM
or process groups itself. Paths (``checkpoints/``, plot dirs) are relative to
the current working directory — entry points chdir into their run directory.

Step gating preserved from the original training code:

- the encoder optimizer steps only when ``train_encoder``;
- the decoder optimizer steps only from ``decoder_start_epoch`` on;
- the predictor and action/proprio optimizers step together, only when a
  predictor exists and ``train_predictor``;
- ``target.post_optim_step(model)`` runs after every step (the EMA hook).
"""

import itertools
import json
import logging
import random
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from jepa_agent.data.trajdict import slice_trajdict_with_t
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.checkpoint import load_checkpoint, save_checkpoint
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.planning.planners.base import NullRun, RunLogger
from jepa_agent.training.evals import err_eval, openloop_rollout, plot_samples

log = logging.getLogger(__name__)

LATEST_CKPT = "checkpoints/model_latest.pt"


def seed_everything(seed: int) -> None:
    """Seed ``random``, numpy's global RNG, and torch (all CUDA devices if present)."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- consumers draw from the legacy global RNG
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizers(model: JEPAWorldModel, training_cfg: Any) -> dict[str, torch.optim.Optimizer]:
    """Per-component optimizers: encoder Adam / predictor AdamW / action+proprio
    AdamW / decoder Adam. The trainer steps each one only when its component is
    trainable this epoch, and every state_dict is checkpointed."""
    optimizers: dict[str, torch.optim.Optimizer] = {
        "encoder": torch.optim.Adam(model.encoder.parameters(), lr=training_cfg.encoder_lr)
    }
    if model.predictor is not None:
        optimizers["predictor"] = torch.optim.AdamW(
            model.predictor.parameters(), lr=training_cfg.predictor_lr
        )
        tokenizer_params = itertools.chain(
            model.action_encoder.parameters(),
            model.proprio_encoder.parameters() if model.proprio_encoder is not None else [],
        )
        optimizers["action_proprio"] = torch.optim.AdamW(
            tokenizer_params, lr=training_cfg.action_encoder_lr
        )
    if model.decoder is not None:
        optimizers["decoder"] = torch.optim.Adam(
            model.decoder.parameters(), lr=training_cfg.decoder_lr
        )
    return optimizers


class MetricAccumulator:
    """Running (count, total) per key; ``flush`` returns the means and resets."""

    def __init__(self) -> None:
        self._stats: OrderedDict[str, tuple[int, float]] = OrderedDict()

    def update(self, logs: Mapping[str, Sequence[float] | torch.Tensor]) -> None:
        for key, value in logs.items():
            values = [value.detach().cpu().item()] if isinstance(value, torch.Tensor) else value
            count, total = self._stats.get(key, (0, 0.0))
            self._stats[key] = (count + len(values), total + float(sum(values)))

    def means(self) -> dict[str, float]:
        """Current means without resetting (for mid-epoch logging)."""
        return {key: total / count for key, (count, total) in self._stats.items()}

    def flush(self) -> dict[str, float]:
        means = self.means()
        self._stats = OrderedDict()
        return means


def init_wandb(
    cfg: Any,
    *,
    name: str | None = None,
    run_id: str | None = None,
    config: dict[str, Any] | None = None,
) -> RunLogger:
    """Start a wandb run from the config's ``wandb.*`` keys.

    ``wandb.mode: disabled`` (the default) returns a no-op logger without even
    importing wandb, so tests and CI never touch the network. Entity/project
    come from config only — never hardcoded.
    """
    wandb_cfg = cfg.get("wandb", None) or {}
    mode = wandb_cfg.get("mode", "disabled")
    if mode in (None, "disabled"):
        return NullRun()

    import wandb

    run = wandb.init(
        entity=wandb_cfg.get("entity"),
        project=wandb_cfg.get("project"),
        mode=mode,
        name=name,
        id=run_id,
        resume="allow",
        config=config,
    )
    log.info("wandb run: %s (mode=%s)", run.id, mode)
    return run


class Trainer:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        training = cfg.training
        self.accelerator = Accelerator(
            mixed_precision=training.get("mixed_precision", "no") or "no"
        )
        self.device = self.accelerator.device
        log.info("device: %s  mixed_precision: %s", self.device, self.accelerator.mixed_precision)

        assert training.batch_size % self.accelerator.num_processes == 0, (
            f"batch_size {training.batch_size} must be divisible by "
            f"{self.accelerator.num_processes} processes"
        )
        per_device_batch = training.batch_size // self.accelerator.num_processes

        seed_everything(training.seed)
        log.info("Loading dataset ...")
        self.datasets, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=cfg.model.num_hist,
            num_pred=cfg.model.num_pred,
            frameskip=cfg.frameskip,
        )
        self.train_traj_dset = traj_dsets["train"]
        self.val_traj_dset = traj_dsets["valid"]
        self.action_dim = self.datasets["train"].action_dim
        self.proprio_dim = self.datasets["train"].proprio_dim

        num_workers = int(training.get("num_workers", 0))
        dataloaders = {
            split: torch.utils.data.DataLoader(
                self.datasets[split],
                batch_size=per_device_batch,
                shuffle=False,  # already shuffled in TrajSlicerDataset
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
            )
            for split in ("train", "valid")
        }

        model = build_jepa_wm(cfg.model, action_dim=self.action_dim, proprio_dim=self.proprio_dim)
        self.train_decoder_cfg = bool(cfg.model.train_decoder)

        self.epoch = 0
        self.total_epochs = int(training.epochs)
        self.save_every_x_epoch = int(training.save_every_x_epoch)
        self.save_every_x_iterations = int(training.get("save_every_x_iterations", 0))
        self.log_every_x_iterations = int(training.get("log_every_x_iterations", 1000))
        self.num_reconstruct_samples = int(training.get("num_reconstruct_samples", 2))
        self.decoder_start_epoch = int(training.get("decoder_start_epoch", 1))
        if self.decoder_start_epoch < 1:
            log.warning(
                "decoder_start_epoch=%s is invalid; clamping to 1", self.decoder_start_epoch
            )
            self.decoder_start_epoch = 1

        # resume from the run directory if a checkpoint is present
        optim_states: dict[str, Any] | None = None
        wandb_run_id: str | None = None
        if Path(LATEST_CKPT).exists():
            ckpt = load_checkpoint(LATEST_CKPT)
            for name, state_dict in ckpt.state_dicts.items():
                getattr(model, name).load_state_dict(state_dict, strict=True)
            optim_states = ckpt.optim_state_dicts
            self.epoch = int(ckpt.meta.get("epoch", 0))
            wandb_run_id = ckpt.meta.get("wandb_run_id")
            log.info("Resuming from epoch %s: %s", self.epoch, LATEST_CKPT)

        optimizers = build_optimizers(model, training)
        for name, state in (optim_states or {}).items():
            if name in optimizers:
                try:
                    optimizers[name].load_state_dict(state)
                    log.info("Loaded %s optimizer state from checkpoint.", name)
                except Exception as exc:
                    log.warning("Failed to load %s optimizer state: %s", name, exc)

        self.model = self.accelerator.prepare(model)
        self.wm = self.accelerator.unwrap_model(self.model)
        self.optimizers = {name: self.accelerator.prepare(opt) for name, opt in optimizers.items()}
        self.dataloaders = {
            split: self.accelerator.prepare(loader) for split, loader in dataloaders.items()
        }

        if self.accelerator.is_main_process:
            self.wandb_run = init_wandb(
                cfg,
                name=cfg.wandb.get("name"),
                run_id=wandb_run_id,
                config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
            )
        else:
            self.wandb_run = NullRun()
        self.metrics = MetricAccumulator()

    def _log_metrics(self, values: Mapping[str, Any]) -> None:
        """Persist metrics locally as well as sending them to the configured logger."""
        with Path("metrics.train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(values)) + "\n")
        self.wandb_run.log(dict(values))

    # -- gating -----------------------------------------------------------

    @property
    def has_predictor(self) -> bool:
        return self.wm.predictor is not None

    @property
    def has_decoder(self) -> bool:
        return self.wm.decoder is not None

    def decoder_training_active(self) -> bool:
        return (
            self.has_decoder and self.train_decoder_cfg and self.epoch >= self.decoder_start_epoch
        )

    # -- checkpointing ------------------------------------------------------

    def save_ckpt(self) -> Path | None:
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return None
        meta = {
            "epoch": self.epoch,
            "frameskip": int(self.cfg.frameskip),
            "wandb_run_id": getattr(self.wandb_run, "id", None),
        }
        optimizers = {name: getattr(opt, "optimizer", opt) for name, opt in self.optimizers.items()}
        path = Path(f"checkpoints/model_{self.epoch}.pt")
        for target in (path, Path(LATEST_CKPT)):
            save_checkpoint(
                target,
                self.wm,
                config=self.cfg.model,
                action_dim=self.action_dim,
                proprio_dim=self.proprio_dim,
                optimizers=optimizers,
                meta=meta,
            )
        log.info("Saved checkpoint to %s", path)
        return path

    # -- loop ---------------------------------------------------------------

    def run(self) -> None:
        init_epoch = self.epoch + 1  # epoch starts from 1
        # training.epochs is the TOTAL budget: a resumed run completes it
        # rather than training that many more epochs.
        for epoch in range(init_epoch, self.total_epochs + 1):
            self.epoch = epoch
            if self.accelerator.is_main_process:
                log.info(
                    "Epoch %s decoder_active=%s (decoder_start_epoch=%s)",
                    epoch,
                    self.decoder_training_active(),
                    self.decoder_start_epoch,
                )
            self.accelerator.wait_for_everyone()
            self.train_epoch()
            self.accelerator.wait_for_everyone()
            self.val_epoch()

            epoch_log = self.metrics.flush()
            epoch_log["epoch"] = epoch
            log.info(
                "Epoch %s  train loss: %.4f  val loss: %.4f",
                epoch,
                epoch_log.get("train_loss", float("nan")),
                epoch_log.get("val_loss", float("nan")),
            )
            if self.accelerator.is_main_process:
                self._log_metrics(epoch_log)

            if epoch % self.save_every_x_epoch == 0:
                self.save_ckpt()

    def _gathered_means(self, tensors: dict[str, torch.Tensor]) -> dict[str, float]:
        gathered = self.accelerator.gather_for_metrics(tensors)
        return {key: value.mean().item() for key, value in gathered.items()}

    def _step_optimizers(self, loss: torch.Tensor, decoder_active: bool) -> None:
        self.optimizers["encoder"].zero_grad()
        if decoder_active:
            self.optimizers["decoder"].zero_grad()
        if self.has_predictor:
            self.optimizers["predictor"].zero_grad()
            self.optimizers["action_proprio"].zero_grad()

        self.accelerator.backward(loss)

        if self.wm.train_encoder:
            self.optimizers["encoder"].step()
        if decoder_active:
            self.optimizers["decoder"].step()
        if self.has_predictor and self.wm.train_predictor:
            self.optimizers["predictor"].step()
            self.optimizers["action_proprio"].step()
        self.wm.target.post_optim_step(self.wm)

    def train_epoch(self) -> None:
        steps_per_epoch = len(self.dataloaders["train"])
        for i, (obs, act, _state) in enumerate(
            tqdm(self.dataloaders["train"], desc=f"Epoch {self.epoch} Train")
        ):
            decoder_active = self.decoder_training_active()
            self.wm.train_decoder = decoder_active
            self.model.train()
            out = self.model(obs, act)
            self._step_optimizers(out.loss, decoder_active)

            components = self._gathered_means(out.loss_components)
            self.metrics.update({f"train_{k}": [v] for k, v in components.items()})

            if i == 0 and decoder_active:
                self._plot_batch(out, obs, phase="train", batch=i)

            if self.log_every_x_iterations > 0 and i > 0 and i % self.log_every_x_iterations == 0:
                val_probe = self._val_probe(decoder_active)
                if self.accelerator.is_main_process:
                    global_step = (self.epoch - 1) * steps_per_epoch + i
                    self._log_metrics(
                        {
                            **self.metrics.means(),
                            **val_probe,
                            "iter": i,
                            "global_step": global_step,
                            "epoch": self.epoch,
                        }
                    )
            if self.save_every_x_iterations > 0 and i > 0 and i % self.save_every_x_iterations == 0:
                self.save_ckpt()

    @torch.no_grad()
    def _val_probe(self, decoder_active: bool) -> dict[str, float]:
        """A fixed held-out subset (the valid loader's first batches — its
        windows are pre-permuted) evaluated at the mid-epoch logging cadence and
        logged as val_* alongside the train running means. Kept out of the
        metric accumulator so epoch-end val averages stay pure full-set numbers."""
        n_batches = int(self.cfg.training.get("val_batches_per_log", 8))
        if n_batches <= 0:
            return {}
        self.model.eval()
        sums: dict[str, float] = {}
        for batch_idx, (obs, act, _state) in enumerate(self.dataloaders["valid"]):
            if batch_idx >= n_batches:
                break
            out = self.model(obs, act)
            for k, v in self._gathered_means(out.loss_components).items():
                sums[k] = sums.get(k, 0.0) + v
        self.model.train()
        return {f"val_{k}": v / max(min(n_batches, batch_idx + 1), 1) for k, v in sums.items()}

    @torch.no_grad()
    def val_epoch(self) -> None:
        decoder_active = self.decoder_training_active()
        self.wm.train_decoder = decoder_active
        self.model.eval()

        if self.has_predictor and len(self.train_traj_dset) > 0:
            for dset, split in ((self.train_traj_dset, "train"), (self.val_traj_dset, "val")):
                rollout_logs = openloop_rollout(
                    self.wm,
                    dset,
                    frameskip=self.cfg.frameskip,
                    num_hist=self.wm.num_hist,
                    seed=self.cfg.training.seed,
                    device=self.device,
                    plotting_dir="rollout_plots" if self.accelerator.is_main_process else None,
                    tag=f"e{self.epoch}_{split}",
                )
                self.metrics.update({f"{split}_{k}": [v] for k, v in rollout_logs.items()})

        self.accelerator.wait_for_everyone()
        for i, (obs, act, _state) in enumerate(
            tqdm(self.dataloaders["valid"], desc=f"Epoch {self.epoch} Valid")
        ):
            out = self.model(obs, act)
            components = self._gathered_means(out.loss_components)
            self.metrics.update({f"val_{k}": [v] for k, v in components.items()})
            if i == 0 and decoder_active:
                self._plot_batch(out, obs, phase="valid", batch=i)

    def _plot_batch(
        self, out: Any, obs: dict[str, torch.Tensor], *, phase: str, batch: int
    ) -> None:
        """First-batch extras: latent error slices + sample grids (decoder runs only)."""
        prefix = "train" if phase == "train" else "val"
        if self.has_predictor and out.z_pred is not None:
            z_obs_out, _z_act = self.wm.separate_emb(out.z_pred)
            z_gt = self.wm.encode_obs(obs)
            # drop absent modalities (proprio ablation) before slicing
            z_gt = {k: v for k, v in z_gt.items() if v is not None}
            z_tgt = slice_trajdict_with_t(z_gt, start_idx=self.wm.num_pred)
            err_logs = err_eval(self.wm, z_obs_out, z_tgt)
            err_means = self._gathered_means(err_logs)
            self.metrics.update({f"{prefix}_{k}": [v] for k, v in err_means.items()})

        if self.accelerator.is_main_process and out.visual_recon is not None:
            plot_samples(
                obs["visual"],
                out.visual_pred,
                out.visual_recon,
                num_pred=self.wm.num_pred,
                out_path=f"{phase}/{phase}_e{str(self.epoch).zfill(5)}_b{batch}.png",
                num_samples=self.num_reconstruct_samples,
            )
