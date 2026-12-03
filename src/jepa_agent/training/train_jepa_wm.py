"""World-model trainer: epoch loop, per-component optimizer gating, checkpointing.

A thin orchestration layer — model composition lives in
:func:`~jepa_agent.models.build.build_jepa_wm`, loss math in the model's
objective (:mod:`jepa_agent.models.objectives`), and checkpoints in
:mod:`jepa_agent.models.checkpoint`. This module also owns the per-component
optimizers; run logging and the metric accumulator are :mod:`jepa_agent.logging`,
seeding is :mod:`jepa_agent.helpers`.

Multi-GPU runs go through ``accelerate launch``; this class never touches SLURM
or process groups itself. Paths (``checkpoints/``, plot dirs) are relative to
the current working directory — entry points chdir into their run directory.

Which parameters train is decided by ``requires_grad``: ``build_jepa_wm``
applies the ``train_*`` config flags and heads their ``trainable`` flag before
the trainer sees the model. Optimizer groups come from ``training.optimizers``
(world-model attribute paths, an optimizer class, an lr), heads included; a
group with nothing trainable is not built, and every trainable parameter must
land in exactly one group. Optional ``training.grad_clip`` clips the global grad
norm before stepping (the pre-clip norm is logged as ``grad_norm``), and
optional ``training.lr_schedule`` scales each group's lr by a warmup-cosine
factor advanced per optimizer step (its optional ``final_fraction`` is the
factor the cosine ends at; default 0). Checkpoints record the lr schedule
(type, warmup and total optimizer steps, final fraction); resume refuses a
changed schedule or horizon.

Loader workers serve frames as uint8 and the trainer scales and transforms each
batch on the device (:func:`~jepa_agent.data.visual_obs.finish_frames`), so a
batch crosses processes and the host-to-device copy at a quarter of the bytes;
the copy itself does not block.

The loss terms that read the ``decoder`` head are disabled before
``decoder_start_epoch`` (the step neither decodes nor scores reconstructions)
and enabled from then on, whether or not the head is trainable: a frozen
decoder still scores, and an attached term still trains the representation
through it. The decoder's optimizer steps from that epoch on; every other
optimizer steps every iteration.
"""

import itertools
import json
import logging
import math
import random
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import (
    DataLoaderConfiguration,
    DistributedDataParallelKwargs,
    broadcast_object_list,
)
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import Sampler
from tqdm import tqdm

import jepa_agent
from jepa_agent.data.feature_cache import check_feature_caches
from jepa_agent.data.stats import require_stats_source, stats_of
from jepa_agent.data.traj_dataset import resolve_episode
from jepa_agent.data.visual_obs import finish_frames, require_frames
from jepa_agent.helpers import move_to_device, seed_everything
from jepa_agent.hub import dataset_provenance, pin_data_path, resolve_data_path
from jepa_agent.logging import MetricAccumulator, NullRun, init_wandb
from jepa_agent.models.base import Modality
from jepa_agent.models.build import build_jepa_wm
from jepa_agent.models.checkpoint import (
    LATEST_CKPT,
    load_checkpoint,
    load_component_state,
    save_checkpoint,
)
from jepa_agent.models.export import export_weights
from jepa_agent.models.jepa_wm import JEPAWorldModel
from jepa_agent.training.evals import err_eval, openloop_rollout, plot_samples

log = logging.getLogger(__name__)

EXPORT_DIR = "export"
DECODER = "decoder"


def _git(cwd: Path, *args: str) -> str | None:
    """``git``'s stdout from ``cwd``, or None when git is absent, fails, or hangs."""
    try:
        out = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _git_commit() -> str | None:
    """The commit of the checkout ``jepa_agent`` runs from, when it is one (a
    wheel install or a ``git archive`` snapshot is not)."""
    root = Path(jepa_agent.__file__).resolve().parents[2]
    # git would walk up from a wheel in <repo>/.venv and name the enclosing
    # repo; the checkout root two levels above the package must be that repo's
    # toplevel, or the code running is not the checkout's
    toplevel = _git(root, "rev-parse", "--show-toplevel")
    if toplevel is None or Path(toplevel).resolve() != root:
        return None
    return _git(root, "rev-parse", "HEAD")


def _serve_uint8_frames(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: this worker's copy of the dataset serves raw uint8
    frames, which :meth:`Trainer._finish_frames` completes on the device. The main
    process's copy, read by open-loop rollouts, keeps serving finished frames."""
    info = torch.utils.data.get_worker_info()
    assert info is not None
    # through the slicer and any subsets to the dataset that loads the frames
    dataset: Any
    dataset, _ = resolve_episode(info.dataset.dataset, 0)  # type: ignore[attr-defined]
    if hasattr(dataset, "frames_uint8"):
        dataset.frames_uint8 = True


def _trainable(module: nn.Module) -> list[nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


def _is_trainable_bn(root: nn.Module, name: str, module: _BatchNorm) -> bool:
    """Whether a BatchNorm module should be recalibrated: tracks running stats and
    is not frozen. Parameter-free (``affine=False``) BNs inherit frozenness from
    their nearest enclosing submodule with parameters."""
    if not module.track_running_stats:
        return False
    params = list(module.parameters())
    if params:
        return any(p.requires_grad for p in params)
    parts = name.split(".")
    for depth in range(len(parts) - 1, 0, -1):
        parent = root.get_submodule(".".join(parts[:depth]))
        parent_params = list(parent.parameters())
        if parent_params:
            return any(p.requires_grad for p in parent_params)
    return False


def _save_rng_state() -> tuple[Any, Any, torch.Tensor, list[torch.Tensor] | None]:
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return (
        random.getstate(),
        np.random.get_state(),  # noqa: NPY002 -- matches seed_everything
        torch.random.get_rng_state(),
        cuda_state,
    )


def _restore_rng_state(state: tuple[Any, Any, torch.Tensor, list[torch.Tensor] | None]) -> None:
    py_state, np_state, torch_cpu_state, torch_cuda_state = state
    random.setstate(py_state)
    np.random.set_state(np_state)  # noqa: NPY002 -- matches seed_everything
    torch.random.set_rng_state(torch_cpu_state)
    if torch_cuda_state is not None:
        torch.cuda.set_rng_state_all(torch_cuda_state)


def warmup_cosine_factor(
    counter: int, *, warmup_steps: int, max_steps: int, final_fraction: float = 0.0
) -> float:
    """stable-pretraining's ``LinearWarmupCosineAnnealingLR`` as LeWM used it:
    linear from 0 over ``warmup_steps`` optimizer steps, then a cosine decay to
    ``final_fraction`` (default 0) at ``max_steps``. The caller owns the counter,
    so the LR stays a pure function of (epoch, step-in-epoch) and resume needs no
    schedule state. Training's last update runs at ``max_steps - 1``, where the
    factor sits above the floor by ``(1 - final_fraction) * (1 - cos(pi / decay)) / 2``
    (``decay = max_steps - warmup_steps``), as in the reference schedule."""
    if counter < warmup_steps:
        return counter / warmup_steps
    decay = max(max_steps - warmup_steps, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * (counter - warmup_steps) / decay))
    return final_fraction + (1.0 - final_fraction) * cosine


class EpochPermutationBatchSampler(Sampler[list[int]]):
    """``training.reshuffle_each_epoch``: a fresh permutation of the training
    windows every epoch, with the incomplete last batch dropped.

    Epoch ``e`` (from 1) reads the ``e``-th permutation drawn from one CPU
    generator seeded with ``seed``, so the order is a function of the seed and
    the epoch: a resumed run rebuilds it, and the sequence over epochs is the
    one a single generator gives when every pass draws its permutation in turn.
    Each permutation is cut into global batches of ``batch_size`` windows; the
    incomplete tail is dropped, so no batch crosses an epoch. A global batch is
    yielded as ``num_processes`` consecutive per-device chunks, which
    accelerate deals out one per process, so every process count trains on the
    same global batches. Set :attr:`epoch` before iterating.
    """

    def __init__(self, num_windows: int, *, batch_size: int, num_processes: int, seed: int):
        if batch_size % num_processes != 0:
            raise ValueError(f"batch_size {batch_size} is not divisible by {num_processes}")
        if num_windows < batch_size:
            raise ValueError(
                f"reshuffle_each_epoch needs at least one full batch: {num_windows} windows "
                f"< batch_size {batch_size}"
            )
        self.num_windows = num_windows
        self.num_processes = num_processes
        self.batch_size = batch_size // num_processes  # per device; accelerate reads it
        self.drop_last = True  # accelerate's shard stops at the last full batch
        self.seed = seed
        self.epoch = 1
        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        self._drawn = 0  # permutations drawn from the generator so far
        self._permutation: list[int] = []

    def permutation(self, epoch: int) -> list[int]:
        """The window order of ``epoch``; consecutive epochs reuse the generator."""
        if epoch < 1:
            raise ValueError(f"epochs count from 1, got {epoch}")
        if epoch < self._drawn:
            self._generator.manual_seed(self.seed)
            self._drawn = 0
        while self._drawn < epoch:
            self._permutation = torch.randperm(self.num_windows, generator=self._generator).tolist()
            self._drawn += 1
        return self._permutation

    def __iter__(self):
        order = self.permutation(self.epoch)
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            yield order[start : start + self.batch_size]

    def __len__(self) -> int:
        return self.num_windows // (self.batch_size * self.num_processes) * self.num_processes


def build_optimizers(model: JEPAWorldModel, training_cfg: Any) -> dict[str, torch.optim.Optimizer]:
    """Optimizers from ``training.optimizers``.

    Each group names world-model attribute paths (``encoder.visual``,
    ``heads.decoder``, ...), a class in ``torch.optim``, an lr, and an optional
    ``weight_decay``; a path that
    resolves to nothing (``encoder.proprio`` without a proprio tokenizer) is
    skipped, and a group with nothing trainable is not built. Every trainable
    parameter must land in exactly one group: anything uncovered or covered
    twice is an error, which is what catches a misspelled path or a head nobody
    assigned a group.
    """
    owner: dict[int, str] = {}  # id(parameter) -> group name

    def claim(name: str, params: list[nn.Parameter]) -> None:
        for p in params:
            if id(p) in owner:
                raise ValueError(
                    f"a parameter is in optimizer groups {owner[id(p)]!r} and {name!r}"
                )
            owner[id(p)] = name

    optimizers: dict[str, torch.optim.Optimizer] = {}
    for name, spec in training_cfg.optimizers.items():
        params: list[nn.Parameter] = []
        for path in spec.modules:
            try:
                module = model.get_submodule(path)
            except AttributeError:
                log.info("optimizer %r: nothing at %r, skipped", name, path)
                continue
            params += _trainable(module)
        claim(name, params)
        if params:
            kwargs: dict[str, Any] = {"lr": float(spec.lr)}
            if spec.get("weight_decay") is not None:
                kwargs["weight_decay"] = float(spec.weight_decay)
            optimizers[name] = getattr(torch.optim, spec.optimizer)(params, **kwargs)

    uncovered = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in owner]
    if uncovered:
        shown = ", ".join(uncovered[:5]) + (" ..." if len(uncovered) > 5 else "")
        raise ValueError(
            f"trainable parameters in no optimizer group: {shown}; add their module to "
            "training.optimizers"
        )
    return optimizers


class Trainer:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        training = cfg.training
        self.max_steps = training.get("max_steps")
        if self.max_steps is not None and (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError("training.max_steps must be a positive integer or null")
        self.decoder_start_epoch = int(training.get("decoder_start_epoch", 1))
        if self.decoder_start_epoch < 1:
            log.warning(
                "decoder_start_epoch=%s is invalid; clamping to 1", self.decoder_start_epoch
            )
            self.decoder_start_epoch = 1
        # Before decoder_start_epoch the decoder head is trainable but unscored,
        # so its parameters produce no gradient; DDP must be told to expect that.
        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=self.decoder_start_epoch > 1
        )
        self.accelerator = Accelerator(
            mixed_precision=training.get("mixed_precision", "no") or "no",
            kwargs_handlers=[ddp_kwargs],
            dataloader_config=DataLoaderConfiguration(non_blocking=True),  # from pinned memory
        )
        self.device = self.accelerator.device
        log.info("device: %s  mixed_precision: %s", self.device, self.accelerator.mixed_precision)

        assert training.batch_size % self.accelerator.num_processes == 0, (
            f"batch_size {training.batch_size} must be divisible by "
            f"{self.accelerator.num_processes} processes"
        )
        per_device_batch = training.batch_size // self.accelerator.num_processes
        self.per_device_batch = int(per_device_batch)

        seed_everything(training.seed)
        log.info("Loading dataset ...")
        # resolve the dataset root once, up front: the loaders read this snapshot
        # (an hf:// root becomes the local directory snapshot_download returned)
        # and the run's provenance names the commit of that snapshot
        data_path = cfg.dataset.get("data_path")
        resolved = None
        if data_path is not None:
            # the main rank pins an hf:// tag to the commit it resolves and every
            # rank reads that commit, from its own cache if nodes do not share one
            shared: list[str | None] = [None]
            if self.accelerator.is_main_process:
                shared[0] = pin_data_path(data_path)
            if self.accelerator.num_processes > 1:
                broadcast_object_list(shared)
            assert shared[0] is not None
            resolved = resolve_data_path(shared[0])
        # a resumed run normalizes with the statistics its checkpoint recorded,
        # not statistics recomputed over whatever the data is now (the loader
        # warns when the two differ)
        resume_ckpt = load_checkpoint(LATEST_CKPT) if Path(LATEST_CKPT).exists() else None
        if resume_ckpt is not None:
            require_stats_source(resume_ckpt.norm_stats, cfg.dataset, LATEST_CKPT)
        self.datasets, traj_dsets = hydra.utils.call(
            cfg.dataset,
            num_hist=cfg.model.predictor.num_hist,
            num_pred=cfg.model.predictor.num_pred,
            frameskip=cfg.frameskip,
            **({"data_path": str(resolved)} if resolved is not None else {}),
            **(
                {"norm_stats": resume_ckpt.norm_stats}
                if resume_ckpt is not None and resume_ckpt.norm_stats is not None
                else {}
            ),
        )
        self.train_traj_dset = traj_dsets["train"]
        self.val_traj_dset = traj_dsets["valid"]
        self.action_dim = self.datasets["train"].action_dim
        self.proprio_dim = self.datasets["train"].proprio_dim
        # the statistics the data was scaled with: saved in every checkpoint, so
        # planning and resume scale the same way without rebuilding the dataset
        self.norm_stats = stats_of(self.train_traj_dset)
        # what the run is: recorded in every checkpoint and carried into exports
        self.git_commit = _git_commit()
        self.dataset_prov = dataset_provenance(data_path, resolved=resolved)
        #: the cache builds the items are read from (VisualObs.cache_records)
        self.cache_prov = [
            record
            for dset in (self.train_traj_dset, self.val_traj_dset)
            for record in getattr(dset, "cache_records", [])
        ]

        num_workers = int(training.get("num_workers", 0))
        # opt-in: drop the incomplete last train batch (off: it is kept)
        self.drop_last = bool(training.get("drop_last", False))
        reshuffle = bool(training.get("reshuffle_each_epoch", False))
        if reshuffle and not self.drop_last:
            # its sampler always drops the tail, so the config has to say so
            raise ValueError(
                "training.reshuffle_each_epoch=true drops the incomplete last batch; "
                "set training.drop_last=true with it"
            )
        # (the reshuffle sampler makes this check itself)
        too_few = len(self.datasets["train"]) < int(training.batch_size)
        if self.drop_last and not reshuffle and too_few:
            raise ValueError(
                f"drop_last needs at least one full batch: {len(self.datasets['train'])} "
                f"windows < batch_size {training.batch_size}"
            )
        dataloaders = {
            split: torch.utils.data.DataLoader(
                self.datasets[split],
                batch_size=per_device_batch,
                shuffle=False,  # already shuffled in TrajSlicerDataset
                drop_last=self.drop_last and split == "train",
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                worker_init_fn=_serve_uint8_frames,
            )
            for split in ("train", "valid")
        }
        # opt-in: a fresh window order every epoch (off: the dataset's one
        # build-time shuffle every epoch, short last batch kept)
        self.train_batch_sampler: EpochPermutationBatchSampler | None = None
        if training.get("reshuffle_each_epoch", False):
            self.train_batch_sampler = EpochPermutationBatchSampler(
                len(self.datasets["train"]),
                batch_size=int(training.batch_size),
                num_processes=self.accelerator.num_processes,
                seed=int(training.seed) + int(training.get("reshuffle_seed_offset", 9999)),
            )
            dataloaders["train"] = torch.utils.data.DataLoader(
                self.datasets["train"],
                batch_sampler=self.train_batch_sampler,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                worker_init_fn=_serve_uint8_frames,
            )

        model = build_jepa_wm(cfg.model, action_dim=self.action_dim, proprio_dim=self.proprio_dim)

        self.epoch = 0
        resume_progress: dict[str, Any] = {}
        self.total_epochs = int(training.epochs)
        self.grad_clip = training.get("grad_clip", None)
        # optional warmup-cosine LR schedule (training.lr_schedule); None = the
        # fixed lr each optimizer was built with. Parsed here, applied per step.
        self.lr_schedule_cfg = training.get("lr_schedule", None)
        self.warmup_steps = 0
        self.total_optimizer_steps = 0
        self.final_lr_fraction = 0.0
        self.save_every_x_epoch = int(training.save_every_x_epoch)
        # epoch-end validation (open-loop rollouts + the full val pass) every n epochs; 0 = never
        self.validate_every_x_epoch = training.get("validate_every_x_epoch", 1)
        if (
            isinstance(self.validate_every_x_epoch, bool)
            or not isinstance(self.validate_every_x_epoch, int)
            or self.validate_every_x_epoch < 0
        ):
            raise ValueError("training.validate_every_x_epoch must be an integer >= 0")
        self.save_every_x_iterations = int(training.get("save_every_x_iterations", 0))
        self.bn_recalibrate_batches = training.get("bn_recalibrate_batches", 0)
        if (
            isinstance(self.bn_recalibrate_batches, bool)
            or not isinstance(self.bn_recalibrate_batches, int)
            or self.bn_recalibrate_batches < 0
        ):
            raise ValueError("training.bn_recalibrate_batches must be an integer >= 0")
        self.log_every_x_iterations = int(training.get("log_every_x_iterations", 1000))
        self.num_reconstruct_samples = int(training.get("num_reconstruct_samples", 2))

        # resume from the run directory if a checkpoint is present
        optim_states: dict[str, Any] | None = None
        wandb_run_id: str | None = None
        if resume_ckpt is not None:
            ckpt = resume_ckpt
            for name, state_dict in ckpt.state_dicts.items():
                load_component_state(getattr(model, name), state_dict)
            optim_states = ckpt.optim_state_dicts
            self.epoch = int(ckpt.meta.get("epoch", 0))
            resume_progress = ckpt.meta
            wandb_run_id = ckpt.meta.get("wandb_run_id")
            # the option changes steps per epoch, so the saved position means
            # something else under the other order
            saved = bool(ckpt.meta.get("reshuffle_each_epoch", False))
            if saved != bool(training.get("reshuffle_each_epoch", False)):
                raise ValueError(
                    f"{LATEST_CKPT} was saved with training.reshuffle_each_epoch={saved}; "
                    "resume with the same setting"
                )
            # so does drop_last. Reshuffled runs always dropped the tail, and
            # their older checkpoints do not carry the key.
            saved_drop = bool(ckpt.meta.get("drop_last", False))
            if self.train_batch_sampler is None and saved_drop != self.drop_last:
                raise ValueError(
                    f"{LATEST_CKPT} was saved with training.drop_last={saved_drop}; "
                    "resume with the same setting"
                )
            saved_stride = int(ckpt.meta.get("window_stride", 1))
            if saved_stride != int(cfg.dataset.get("window_stride", 1)):
                raise ValueError(
                    f"{LATEST_CKPT} was saved with dataset.window_stride={saved_stride}; "
                    "resume with the same setting"
                )
            log.info("Resuming from epoch %s: %s", self.epoch, LATEST_CKPT)
        self._check_feature_cache(cfg, model)  # against the encoder as resumed
        # whether the weights have moved since the last save_ckpt (identically
        # on every rank); the end-of-run export checkpoints first when set
        self._unsaved = False

        optimizers = build_optimizers(model, training)
        # each group's configured lr: the schedule multiplies it, and optimizer
        # state loaded below must not be able to overwrite it
        self.base_lrs = {name: float(opt.param_groups[0]["lr"]) for name, opt in optimizers.items()}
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
        if self.train_batch_sampler is not None:
            # With batch_sampler=, PyTorch reports drop_last=False even though
            # our sampler drops the tail. Accelerate must not trim metric gathers.
            self.dataloaders["train"]._drop_last = True
        self.steps_per_epoch = len(self.dataloaders["train"])
        self.global_step = int(
            resume_progress.get("global_step", self.epoch * self.steps_per_epoch)
        )
        self.step_in_epoch = int(resume_progress.get("step_in_epoch", self.steps_per_epoch))
        if self.lr_schedule_cfg is not None:
            self._init_lr_schedule()
        # a cosine checkpoint's lr is a function of its horizon, so a changed
        # horizon would resume onto a different curve. Older checkpoints lack the key.
        if "lr_schedule" in resume_progress:
            saved_schedule = resume_progress["lr_schedule"]
            current_schedule = self._schedule_meta()
            if saved_schedule != current_schedule:
                raise ValueError(
                    f"{LATEST_CKPT} was saved with lr schedule {saved_schedule}, the config "
                    f"gives {current_schedule}; resume with the same schedule and horizon"
                )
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

    def _check_feature_cache(self, cfg: DictConfig, model: JEPAWorldModel) -> None:
        """The feature caches of every split must match the run's encoder, as resumed
        (:func:`~jepa_agent.data.feature_cache.check_feature_caches`); and a batch without
        frames (no frame cache beside the features) has nothing for a decoder to
        reconstruct."""
        dsets = (self.train_traj_dset, self.val_traj_dset)
        metas = check_feature_caches(dsets, cfg, model.encoder)
        if not metas:
            return
        if DECODER in model.heads:
            require_frames(dsets, "the decoder head reconstructs frames")
        log.info(
            "Training on frozen features of splits %s", ", ".join(str(m["split"]) for m in metas)
        )

    @property
    def has_decoder(self) -> bool:
        return DECODER in self.wm.heads

    def decoder_active(self) -> bool:
        """The decoder is scored (and, when trainable, stepped) from ``decoder_start_epoch`` on."""
        return self.has_decoder and self.epoch >= self.decoder_start_epoch

    def _gate_decoder_terms(self, active: bool) -> None:
        """Before ``decoder_start_epoch`` the decoder is neither trained nor
        scored: the terms reading it are switched off, so the step skips the
        decode entirely (and the total loss excludes reconstruction). The gate
        follows the schedule only; a frozen decoder keeps its terms."""
        for _name, term in self.wm.objective.terms():
            if term.head == DECODER:
                term.enabled = active

    # -- checkpointing ------------------------------------------------------

    def _recalibratable_bns(self) -> list[_BatchNorm]:
        """Trainable BatchNorm modules in ``self.wm`` that track running statistics."""
        return [
            module
            for name, module in self.wm.named_modules()
            if isinstance(module, _BatchNorm) and _is_trainable_bn(self.wm, name, module)
        ]

    @torch.no_grad()
    def _recalibrate_bn(self) -> None:
        """Re-estimate running statistics of trainable BatchNorm layers over up to
        ``self.bn_recalibrate_batches`` training batches with cumulative averaging
        (``momentum=None``) and non-BN layers (e.g. dropout, frozen modules) in eval
        mode. Uses a separate iterator and restores RNG state so training data order
        and randomness are untouched."""
        bns = self._recalibratable_bns()
        if not bns:
            return
        train_dset = self.datasets["train"]
        if len(train_dset) == 0:
            return

        rng_state = _save_rng_state()
        prev_modes = {module: module.training for module in self.wm.modules()}
        prev_momentum = [bn.momentum for bn in bns]
        prev_stats = [
            (
                bn.running_mean.clone() if bn.running_mean is not None else None,
                bn.running_var.clone() if bn.running_var is not None else None,
                bn.num_batches_tracked.clone() if bn.num_batches_tracked is not None else None,
            )
            for bn in bns
        ]
        completed = False
        try:
            self.wm.eval()
            for bn in bns:
                bn.momentum = None
                bn.reset_running_stats()
                bn.train()

            loader = torch.utils.data.DataLoader(
                train_dset,
                batch_size=self.per_device_batch,
                shuffle=True,
                drop_last=len(train_dset) >= self.per_device_batch,
                generator=torch.Generator(device="cpu").manual_seed(int(self.cfg.training.seed)),
                num_workers=0,
            )
            for obs, act, _state in itertools.islice(loader, self.bn_recalibrate_batches):
                obs = move_to_device(dict(obs), self.device)
                obs = self._finish_frames(obs, "train")
                act = act.to(self.device)
                with self.accelerator.autocast():
                    z = self.wm.encode(obs)
                    self.wm.predict(z[:, : self.wm.num_hist], act[:, : self.wm.num_hist])
            completed = True
        finally:
            for bn, momentum, (mean, var, count) in zip(
                bns, prev_momentum, prev_stats, strict=True
            ):
                bn.momentum = momentum
                if not completed or (
                    bn.num_batches_tracked is not None and int(bn.num_batches_tracked.item()) == 0
                ):
                    if mean is not None and bn.running_mean is not None:
                        bn.running_mean.copy_(mean)
                    if var is not None and bn.running_var is not None:
                        bn.running_var.copy_(var)
                    if count is not None and bn.num_batches_tracked is not None:
                        bn.num_batches_tracked.copy_(count)
            for module, was_training in prev_modes.items():
                module.train(was_training)
            _restore_rng_state(rng_state)

    def save_ckpt(self, *, step: bool = False) -> Path | None:
        """Write ``model_latest.pt`` and a named copy: ``model_<epoch>.pt`` at the end
        of an epoch, or ``model_step<global_step>.pt`` for a step save, so step saves
        in the same epoch do not overwrite each other."""
        self.accelerator.wait_for_everyone()
        self._unsaved = False  # cleared here on every rank, so they stay agreed
        if self.bn_recalibrate_batches > 0:
            if self.accelerator.is_main_process:
                self._recalibrate_bn()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for bn in self._recalibratable_bns():
                    for buffer in (bn.running_mean, bn.running_var, bn.num_batches_tracked):
                        if buffer is not None:
                            torch.distributed.broadcast(buffer, src=0)
        if not self.accelerator.is_main_process:
            return None
        meta: dict[str, Any] = {
            "epoch": self.epoch,
            "frameskip": int(self.cfg.frameskip),
            "wandb_run_id": getattr(self.wandb_run, "id", None),
        }
        meta.update(global_step=self.global_step, step_in_epoch=self.step_in_epoch)
        meta["reshuffle_each_epoch"] = self.train_batch_sampler is not None
        meta["drop_last"] = self.drop_last
        meta["window_stride"] = int(self.cfg.dataset.get("window_stride", 1))
        if env_name := self.cfg.get("env", {}).get("name"):
            meta["env"] = str(env_name)  # the environment the run trained on
        if self.git_commit:
            meta["git_commit"] = self.git_commit
        meta["lr_schedule"] = self._schedule_meta()
        if self.dataset_prov:
            meta["dataset"] = self.dataset_prov
        if self.cache_prov:
            meta["caches"] = self.cache_prov
        optimizers = {name: getattr(opt, "optimizer", opt) for name, opt in self.optimizers.items()}
        name = f"model_step{self.global_step}.pt" if step else f"model_{self.epoch}.pt"
        path = Path("checkpoints") / name
        for target in (path, Path(LATEST_CKPT)):
            save_checkpoint(
                target,
                self.wm,
                config=self.cfg.model,
                action_dim=self.action_dim,
                proprio_dim=self.proprio_dim,
                optimizers=optimizers,
                meta=meta,
                norm_stats=self.norm_stats,
            )
        log.info("Saved checkpoint to %s", path)
        return path

    # -- loop ---------------------------------------------------------------

    def run(self) -> None:
        init_epoch = self.epoch + 1  # epoch starts from 1
        if self.step_in_epoch < self.steps_per_epoch:
            init_epoch = max(1, self.epoch)  # finish the checkpoint's partial epoch
        # training.epochs is the TOTAL budget: a resumed run completes it
        # rather than training that many more epochs.
        for epoch in range(init_epoch, self.total_epochs + 1):
            if self.max_steps is not None and self.global_step >= self.max_steps:
                break
            if epoch != self.epoch:
                self.step_in_epoch = 0
            self.epoch = epoch
            if self.accelerator.is_main_process:
                log.info(
                    "Epoch %s decoder_active=%s (decoder_start_epoch=%s)",
                    epoch,
                    self.decoder_active(),
                    self.decoder_start_epoch,
                )
            self.accelerator.wait_for_everyone()
            self.train_epoch()
            self.accelerator.wait_for_everyone()
            if self.validate_every_x_epoch and epoch % self.validate_every_x_epoch == 0:
                self.val_epoch()

            epoch_log = self.metrics.flush()
            epoch_log["epoch"] = epoch
            epoch_log["global_step"] = self.global_step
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

        if self.max_steps is not None and self._unsaved:
            self.save_ckpt()
        self._export_weights()

    def _export_weights(self) -> None:
        """``training.export_weights``: the final checkpoint as safetensors +
        ``config.json`` in ``export/``. Only at the end of a successful run — an
        exception above skips this — and it reads the checkpoint file, so the
        export is identical to the standalone one. The final state is
        checkpointed first when the save cadence did not reach it: an epoch the
        cadence skipped, or steps past an intra-epoch checkpoint."""
        if not self.cfg.training.get("export_weights", False):
            return
        if self._unsaved:
            self.save_ckpt()  # every rank takes part in its barrier
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        if not Path(LATEST_CKPT).exists():
            log.warning("export_weights: no %s to export; skipped", LATEST_CKPT)
            return
        export_weights(LATEST_CKPT, EXPORT_DIR)

    def _finish_frames(self, obs: dict[str, torch.Tensor], split: str) -> dict[str, torch.Tensor]:
        """Scale and transform the uint8 frames loader workers serve, on the device; a batch
        loaded in this process (``num_workers=0``) arrives finished."""
        visual = obs.get(Modality.VISUAL)
        if visual is None or visual.dtype != torch.uint8:
            return obs
        dataset: Any
        dataset, _ = resolve_episode(self.datasets[split].dataset, 0)
        return {**obs, Modality.VISUAL: finish_frames(visual, dataset.transform)}

    def _gathered_means(self, tensors: dict[str, torch.Tensor]) -> dict[str, float]:
        gathered = self.accelerator.gather_for_metrics(tensors)
        return {key: value.mean().item() for key, value in gathered.items()}

    def _active_optimizers(self, decoder_active: bool) -> list[str]:
        """Every optimizer steps, except the decoder's before its start epoch."""
        return [name for name in self.optimizers if name != DECODER or decoder_active]

    def _init_lr_schedule(self) -> None:
        """``training.lr_schedule``: ``warmup_cosine`` with ``warmup_fraction`` and
        optional ``final_fraction`` (default 0)."""
        schedule = self.lr_schedule_cfg
        if str(schedule.type) != "warmup_cosine":
            raise ValueError(f"unsupported lr_schedule.type {schedule.type!r}: warmup_cosine")
        self.total_optimizer_steps = self.total_epochs * self.steps_per_epoch
        if self.max_steps is not None:
            self.total_optimizer_steps = min(self.total_optimizer_steps, self.max_steps)
        self.warmup_steps = max(
            1, int(float(schedule.warmup_fraction) * self.total_optimizer_steps)
        )
        final_fraction = schedule.get("final_fraction", 0.0)
        if (
            isinstance(final_fraction, bool)
            or not isinstance(final_fraction, int | float)
            or not 0.0 <= float(final_fraction) <= 1.0
        ):
            raise ValueError("training.lr_schedule.final_fraction must be a number in [0, 1]")
        self.final_lr_fraction = float(final_fraction)

    def _schedule_meta(self) -> dict[str, Any] | None:
        """The lr schedule as it runs (None without one), for checkpoint meta."""
        if self.lr_schedule_cfg is None:
            return None
        return {
            "type": str(self.lr_schedule_cfg.type),
            # the counter is rebuilt from (epoch, step-in-epoch), so it also depends on this
            "steps_per_epoch": int(self.steps_per_epoch),
            "warmup_steps": int(self.warmup_steps),
            "total_optimizer_steps": int(self.total_optimizer_steps),
            "final_fraction": float(self.final_lr_fraction),
        }

    def _apply_lr(self, epoch: int, step: int) -> dict[str, list[float]]:
        """Set every optimizer's lr for this iteration and return it per group,
        keyed ``lr_<name>``. The counter is the global optimizer step, a pure
        function of (epoch, step-in-epoch), so resume needs no schedule state."""
        counter = (epoch - 1) * self.steps_per_epoch + step
        factor = warmup_cosine_factor(
            counter,
            warmup_steps=self.warmup_steps,
            max_steps=self.total_optimizer_steps,
            final_fraction=self.final_lr_fraction,
        )
        lrs = {}
        for name, opt in self.optimizers.items():
            lr = self.base_lrs[name] * factor
            for group in opt.param_groups:
                group["lr"] = lr
            lrs[f"lr_{name}"] = [lr]
        return lrs

    def _step_optimizers(self, loss: torch.Tensor, decoder_active: bool) -> torch.Tensor | None:
        """Backward + step, optionally clipping the global grad norm first.
        Returns the pre-clip norm when ``training.grad_clip`` is set."""
        for opt in self.optimizers.values():
            opt.zero_grad()
        self.accelerator.backward(loss)
        grad_norm: torch.Tensor | None = None
        if self.grad_clip is not None:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            grad_norm = self.accelerator.clip_grad_norm_(trainable, float(self.grad_clip))
        for name in self._active_optimizers(decoder_active):
            self.optimizers[name].step()
        self._unsaved = True  # the weights moved; model_latest.pt is no longer them
        return grad_norm

    def train_epoch(self) -> None:
        # a mid-epoch checkpoint resumes at its next batch, without loading the skipped ones
        start_step = self.step_in_epoch
        if self.train_batch_sampler is not None:
            self.train_batch_sampler.epoch = self.epoch
        loader = self.dataloaders["train"]
        if start_step:
            loader = self.accelerator.skip_first_batches(loader, start_step)
            if self.drop_last:
                # Accelerate's skip wrapper does not preserve _drop_last.
                loader._drop_last = True
        for i, (obs, act, _state) in enumerate(
            tqdm(loader, desc=f"Epoch {self.epoch} Train"), start=start_step
        ):
            if self.max_steps is not None and self.global_step >= self.max_steps:
                break
            decoder_active = self.decoder_active()
            self._gate_decoder_terms(decoder_active)
            self.model.train()
            lr_logs = self._apply_lr(self.epoch, i) if self.lr_schedule_cfg is not None else {}
            obs = self._finish_frames(obs, "train")
            out = self.model(obs, act, optimizer_step=self.global_step)
            grad_norm = self._step_optimizers(out.loss, decoder_active)
            self.global_step += 1
            self.step_in_epoch = i + 1

            logs = self._gathered_means(out.logs)
            self.metrics.update({f"train_{k}": [v] for k, v in logs.items()})
            if grad_norm is not None:
                self.metrics.update({"grad_norm": [grad_norm.item()]})
            self.metrics.update(lr_logs)

            if i == 0 and decoder_active:
                self._plot_batch(out, obs, phase="train", batch=i)

            # iteration cadences count completed optimizer steps across epochs,
            # so an interval longer than an epoch still fires
            if (
                self.log_every_x_iterations > 0
                and self.global_step % self.log_every_x_iterations == 0
            ):
                val_probe = self._val_probe()
                if self.accelerator.is_main_process:
                    self._log_metrics(
                        {
                            **self.metrics.means(),
                            **val_probe,
                            "iter": i,
                            "global_step": self.global_step,
                            "epoch": self.epoch,
                        }
                    )
            if (
                self.save_every_x_iterations > 0
                and self.global_step % self.save_every_x_iterations == 0
            ):
                self.save_ckpt(step=True)
            if self.max_steps is not None and self.global_step >= self.max_steps:
                break

    @torch.no_grad()
    def _val_probe(self) -> dict[str, float]:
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
            obs = self._finish_frames(obs, "valid")
            out = self.model(obs, act, optimizer_step=self.global_step)
            for k, v in self._gathered_means(out.logs).items():
                sums[k] = sums.get(k, 0.0) + v
        self.model.train()
        return {f"val_{k}": v / max(min(n_batches, batch_idx + 1), 1) for k, v in sums.items()}

    @torch.no_grad()
    def val_epoch(self) -> None:
        decoder_active = self.decoder_active()
        self._gate_decoder_terms(decoder_active)
        self.model.eval()

        if len(self.train_traj_dset) > 0:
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
            obs = self._finish_frames(obs, "valid")
            out = self.model(obs, act, optimizer_step=self.global_step)
            logs = self._gathered_means(out.logs)
            self.metrics.update({f"val_{k}": [v] for k, v in logs.items()})
            if i == 0 and decoder_active:
                self._plot_batch(out, obs, phase="valid", batch=i)

    @torch.no_grad()
    def _plot_batch(
        self, out: Any, obs: dict[str, torch.Tensor], *, phase: str, batch: int
    ) -> None:
        """First-batch extras: per-modality latent error slices + sample grids
        of decoded predictions and reconstructions (decoder runs only)."""
        prefix = "train" if phase == "train" else "val"
        z_pred_split = self.wm.encoder.split(out.z_pred.detach())
        z_tgt_split = self.wm.encoder.split(out.z[:, self.wm.num_pred :].detach())
        err_logs = err_eval(z_pred_split, z_tgt_split, num_pred=self.wm.num_pred)
        err_means = self._gathered_means(err_logs)
        self.metrics.update({f"{prefix}_{k}": [v] for k, v in err_means.items()})

        if self.accelerator.is_main_process and self.has_decoder:
            plot_samples(
                obs[Modality.VISUAL],
                self.wm.decode(out.z_pred.detach()),
                self.wm.decode(out.z.detach()),
                num_pred=self.wm.num_pred,
                out_path=f"{phase}/{phase}_e{str(self.epoch).zfill(5)}_b{batch}.png",
                num_samples=self.num_reconstruct_samples,
            )
