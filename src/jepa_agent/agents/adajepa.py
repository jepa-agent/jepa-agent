"""Test-time adaptation of the world model on executed trajectory segments.

Two layers on purpose (docs/design/agents.md, "Adaptation"):

- :class:`AdaJEPATrainer` — the weight-update mechanics: the adapted parameter
  subsets (passed in, resolved from :func:`select_params` modes),
  snapshot/restore, and the same 1-step latent prediction loss as training
  (:func:`jepa_agent.models.objectives.prediction_mse`) in a sliding window.
  Defaults follow the paper: one adaptation step on the predictor's last
  transformer block and the encoder's head.
- :class:`AdaJEPAAdaptation` — the episode-scoped protocol behind the agent's
  ``adapt`` verb (:class:`~jepa_agent.agents.adaptation.Adaptation`): a replay
  buffer of executed segments (``recent<N>``/``hard<N>`` trimming), a finetune
  cadence counted in replans, and weight restoration at episode boundaries.

Which parameters adaptation may touch is an experiment config choice
(``adapt.predictor_params`` / ``adapt.encoder_params``, resolved here by
:func:`select_params`) — model components carry no TTA knowledge.

The variation axis for continual learning is the strategy: a never-reset
learner or a cross-episode buffer is a new ``Adaptation`` over the same
trainer. The paper's per-trajectory independent adaptation is the driver-level
batch-1 protocol, not logic here.
"""

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from jepa_agent.agents.adaptation import Adaptation
from jepa_agent.data.preprocessor import Preprocessor
from jepa_agent.data.trajdict import move_to_device
from jepa_agent.envs.core import Feedback
from jepa_agent.modalities import Modality
from jepa_agent.models.objectives import PredMSE, TargetMode, prediction_mse

log = logging.getLogger(__name__)


def select_params(module: nn.Module, mode: str) -> list[nn.Parameter]:
    """Resolve a parameter-selection mode to the parameters test-time
    adaptation may update.

    Modes:

    - ``"all"`` — every parameter of the module.
    - ``"last_child"`` — the last registered submodule (typically a projection
      head): the paper's encoder adaptation.
    - ``"last_block"`` — the last transformer block plus the final norm
      (modules exposing ``.transformer.layers`` / ``.transformer.norm``, e.g.
      ``ViTPredictor``): the paper's predictor adaptation.
    - ``"non_backbone"`` — every parameter not under a frozen ``.base_model``
      backbone (DINO-style encoders without a dedicated projector).
    - ``"projector"`` — the ``.projector`` submodule (DINO channel/global
      projectors).
    """
    if mode == "all":
        return list(module.parameters())
    if mode == "last_child":
        children = list(module.named_children())
        if not children:
            raise ValueError(f"{type(module).__name__} has no submodules for mode 'last_child'")
        return list(children[-1][1].parameters())
    if mode == "last_block":
        transformer = getattr(module, "transformer", None)
        if transformer is None or not hasattr(transformer, "layers"):
            raise ValueError(
                f"{type(module).__name__} exposes no .transformer.layers for mode 'last_block'"
            )
        return [
            *transformer.layers[-1].parameters(),
            *transformer.norm.parameters(),
        ]
    if mode == "non_backbone":
        return [p for name, p in module.named_parameters() if not name.startswith("base_model.")]
    if mode == "projector":
        projector = getattr(module, "projector", None)
        if projector is None:
            raise ValueError(f"{type(module).__name__} has no .projector for mode 'projector'")
        return list(projector.parameters())
    raise ValueError(
        f"Unknown parameter-selection mode {mode!r}; expected one of: "
        "all, last_child, last_block, non_backbone, projector"
    )


def _resolve_params(
    module: nn.Module, selection: "str | Sequence[nn.Parameter]", role: str
) -> list[nn.Parameter]:
    params = select_params(module, selection) if isinstance(selection, str) else list(selection)
    log.info("AdaJEPA %s adaptation: %d tensors (selection=%s).", role, len(params), selection)
    return params


def _visual_backbone(wm: Any) -> nn.Module:
    """The encoder the paper adapts: the visual backbone inside the fused
    observation encoder (``encoder.visual``), or the encoder itself when it has
    no such child."""
    return getattr(wm.encoder, "visual", wm.encoder)


def _target_mode(wm: Any) -> TargetMode:
    """The training objective's prediction-target mode (stop-grad unless a
    ``PredMSE`` term says otherwise), mirrored by test-time adaptation."""
    for term in getattr(wm.objective, "losses", {}).values():
        if isinstance(term, PredMSE):
            return term.target
    return TargetMode.SG


class AdaJEPATrainer:
    """Adapts the predictor (and optionally the encoder) between replans.

    The adapted parameter subsets are passed in — as :func:`select_params`
    mode names or explicit parameter sequences — so any encoder/predictor is
    adaptable without this class (or the components) hard-coding a selection.
    """

    def __init__(
        self,
        wm: Any,  # a JEPAWorldModel (encode/predict/objective)
        lr: float,
        steps: int = 1,
        optimizer_name: str = "adam",
        finetune_encoder: bool = True,
        encoder_lr: float | None = None,
        predictor_params: "str | Sequence[nn.Parameter]" = "last_block",
        encoder_params: "str | Sequence[nn.Parameter]" = "last_child",
    ) -> None:
        self.wm = wm
        self.lr = lr
        self.encoder_lr = encoder_lr if encoder_lr is not None else lr
        self.steps = steps
        self.optimizer_name = optimizer_name.lower()
        self.finetune_encoder = finetune_encoder
        self.device = next(wm.parameters()).device
        self._ada_predictor_params = _resolve_params(wm.predictor, predictor_params, "predictor")
        self._ada_encoder_params = (
            _resolve_params(_visual_backbone(wm), encoder_params, "encoder")
            if finetune_encoder
            else []
        )
        self._snapshot = self._take_snapshot()

    def _take_snapshot(self):
        """Snapshot the tensors adaptation can touch: selected params + train-mode
        buffers (e.g. BN stats)."""
        tensors = list(self._ada_predictor_params)
        tensors += [b for _, b in self.wm.predictor.named_buffers()]
        if self.finetune_encoder:
            tensors += self._ada_encoder_params
            tensors += [b for _, b in self.wm.encoder.named_buffers()]
        return [(t, t.detach().clone()) for t in tensors]

    @torch.no_grad()
    def reset(self):
        """Restore the pre-adaptation values of the adapted tensors."""
        for tensor, saved in self._snapshot:
            tensor.copy_(saved)

    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        """Run ``steps`` optimization steps on the given trajectory segments.

        merge=True concatenates temporally contiguous segments into one long
        sequence; use merge=False for non-contiguous segments.
        Returns the per-step prediction losses.
        """
        if not obs_seqs or self.steps <= 0:
            return []
        if merge and len(obs_seqs) > 1:
            obs_seqs, act_seqs = self._merge_segments(obs_seqs, act_seqs)
        segments = [self._prepare_segment(o, a) for o, a in zip(obs_seqs, act_seqs, strict=True)]
        if not self.finetune_encoder:
            # Encoder frozen: embeddings can be precomputed once.
            with torch.no_grad():
                all_z = [self.wm.encode(o).detach() for o, _a in segments]

        self._set_requires_grad(self.wm.predictor, self._ada_predictor_params, True)
        self.wm.predictor.train()
        if self.finetune_encoder:
            self._set_requires_grad(self.wm.encoder, self._ada_encoder_params, True)
            self.wm.encoder.train()
            base_model = getattr(_visual_backbone(self.wm), "base_model", None)
            if base_model is not None:
                base_model.eval()  # keep the frozen backbone in eval mode

        optimizer = self._make_optimizer()
        detach_src = not self.finetune_encoder
        # Mirror the training-time target decision: only an online target lets
        # gradients flow into the target branch.
        detach_tgt = (
            True if not self.finetune_encoder else _target_mode(self.wm) is not TargetMode.ONLINE
        )
        step_losses = []
        for step in range(self.steps):
            optimizer.zero_grad()
            if self.finetune_encoder:
                # Re-encode each step so gradients reach the encoder.
                all_z = [self.wm.encode(o) for o, _a in segments]
            loss = torch.stack(
                [
                    self._prediction_loss(z, a, detach_src=detach_src, detach_tgt=detach_tgt)
                    for z, (_o, a) in zip(all_z, segments, strict=True)
                ]
            ).mean()
            loss.backward()
            optimizer.step()
            step_losses.append(loss.item())
            log.info("AdaJEPA step %d/%d  pred_loss=%.6f", step + 1, self.steps, step_losses[-1])

        self.wm.predictor.eval()
        self._set_requires_grad(self.wm.predictor, self._ada_predictor_params, False)
        if self.finetune_encoder:
            self.wm.encoder.eval()
            self._set_requires_grad(self.wm.encoder, self._ada_encoder_params, False)
        return step_losses

    @torch.no_grad()
    def score_segments(self, obs_seqs: list, act_seqs: list) -> list:
        """Prediction loss per segment under the current weights (higher = harder)."""
        scores = []
        for o, a in zip(obs_seqs, act_seqs, strict=True):
            obs, act = self._prepare_segment(o, a)
            scores.append(float(self._prediction_loss(self.wm.encode(obs), act)))
        return scores

    @staticmethod
    def _set_requires_grad(module, ada_params, enabled: bool):
        """Freeze all params of ``module``; if enabled, re-enable the adapted subset."""
        for p in module.parameters():
            p.requires_grad_(False)
        if enabled:
            for p in ada_params:
                p.requires_grad_(True)

    def _make_optimizer(self):
        param_groups = [{"params": self._ada_predictor_params, "lr": self.lr}]
        if self.finetune_encoder:
            param_groups.append({"params": self._ada_encoder_params, "lr": self.encoder_lr})
            log.info(
                "AdaJEPA optimizer: predictor_lr=%.2e  encoder_lr=%.2e", self.lr, self.encoder_lr
            )
        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD,
        }
        if self.optimizer_name not in optimizers:
            raise ValueError(f"Unknown AdaJEPA optimizer: {self.optimizer_name!r}")
        return optimizers[self.optimizer_name](param_groups)

    def _prepare_segment(self, obs, act):
        """Move one (obs, act) segment to device: T+1 frames and the T actions
        taken at frames 0..T-1 (the last frame never appears in a source window,
        so it needs no action)."""
        obs = move_to_device({k: v.clone() for k, v in obs.items()}, self.device)
        return obs, act.to(self.device)

    @staticmethod
    def _merge_segments(obs_seqs, act_seqs):
        """Concatenate contiguous segments; the last frame of segment i equals
        the first frame of segment i+1, so the duplicate frame is dropped."""
        obs = {k: v.clone() for k, v in obs_seqs[0].items()}
        act = act_seqs[0]
        for obs_i, act_i in zip(obs_seqs[1:], act_seqs[1:], strict=True):
            for k in obs:
                obs[k] = torch.cat([obs[k], obs_i[k][:, 1:]], dim=1)
            act = torch.cat([act, act_i], dim=1)
        return [obs], [act]

    def _prediction_loss(
        self,
        z: torch.Tensor,
        act: torch.Tensor,
        detach_src: bool = True,
        detach_tgt: bool = True,
    ) -> torch.Tensor:
        """Sliding-window 1-step latent MSE — the same term as training's
        ``pred_mse``, via :func:`prediction_mse`.

        z: (b, T+1, p, d) embeddings of T+1 frames; act: (b, T, action_dim)
        actions taken at frames 0..T-1.
        """
        T = z.shape[1] - 1
        if T < 1:
            return torch.tensor(0.0, device=self.device)
        window = min(self.wm.num_hist, T)
        losses = []
        for t in range(T - window + 1):
            z_src = z[:, t : t + window]
            a_src = act[:, t : t + window]
            z_tgt = z[:, t + 1 : t + 1 + window]
            if detach_src:
                z_src = z_src.detach()
            if detach_tgt:
                z_tgt = z_tgt.detach()
            z_pred = self.wm.predict(z_src, a_src)
            losses.append(prediction_mse(z_pred, z_tgt))
        return torch.stack(losses).mean()


def _parse_replay_buffer(cfg: Any) -> tuple[str | None, int]:
    """false -> keep all segments; 'recent<N>' keeps the last N;
    'hard<N>' keeps the N with the highest prediction loss."""
    if not cfg:
        return None, 0
    m = re.match(r"(recent|hard)(\d+)$", str(cfg))
    if not m:
        raise ValueError(
            f"Invalid replay_buffer: {cfg!r}; expected false, 'recent<N>', or 'hard<N>'"
        )
    return m.group(1), int(m.group(2))


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class AdaJEPAAdaptation(Adaptation):
    """Finetune the world model on executed segments between replans.

    ``on_feedback`` turns each executed block into a training segment (the
    env-stride feedback frames subsampled to the frameskip stride, aligned
    with the executed fs actions), maintains the replay buffer, and runs the
    trainer every ``finetune_every`` replans. ``begin_episode`` restores the
    pre-adaptation weights and clears all protocol state, so every episode
    adapts independently from the same snapshot.
    """

    def __init__(
        self,
        wm: Any,  # a JEPAWorldModel (encode/predict/objective)
        preprocessor: Preprocessor,
        frameskip: int,
        *,
        lr: float = 5e-4,
        steps: int = 1,
        optimizer: str = "adam",
        finetune_every: int = 1,
        replay_buffer: Any = False,
        finetune_encoder: bool = True,
        encoder_lr: float | None = None,
        predictor_params: "str | Sequence[nn.Parameter]" = "last_block",
        encoder_params: "str | Sequence[nn.Parameter]" = "last_child",
    ) -> None:
        if finetune_every < 1:
            raise ValueError(f"finetune_every must be >= 1, got {finetune_every}")
        self.preprocessor = preprocessor
        self.frameskip = frameskip
        self.finetune_every = finetune_every
        self.replay_mode, self.replay_size = _parse_replay_buffer(replay_buffer)
        self.trainer = AdaJEPATrainer(
            wm=wm,
            lr=lr,
            steps=steps,
            optimizer_name=optimizer,
            finetune_encoder=finetune_encoder,
            encoder_lr=encoder_lr,
            predictor_params=predictor_params,
            encoder_params=encoder_params,
        )
        self._obs_buffer: list[dict[Modality, torch.Tensor]] = []
        self._act_buffer: list[torch.Tensor] = []
        self._episode_idx_buffer: list[np.ndarray] = []
        """Which episodes of the batch each buffered segment covers."""
        self._segment_scores: list[float] = []
        self._num_replans = 0

    def begin_episode(self) -> None:
        """Episode boundary: restore the pre-adaptation weights and clear the
        replay buffer and cadence counter (independent adaptation)."""
        self.trainer.reset()
        self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []
        self._episode_idx_buffer = []
        self._num_replans = 0

    def restore(self) -> None:
        """Restore the pre-adaptation weights without touching protocol state.
        The evaluation layer calls this after the last episode so final
        metrics come from the model exactly as it entered planning."""
        self.trainer.reset()

    def on_feedback(self, feedback: Feedback) -> dict[str, Any] | None:
        obs_seq, act_seq = self._extract_segment(feedback)
        self._obs_buffer.append(obs_seq)
        self._act_buffer.append(act_seq)
        self._episode_idx_buffer.append(np.asarray(feedback.episode_idx))
        self._trim_buffer()
        self._num_replans += 1
        if self._num_replans % self.finetune_every:
            return None
        _cuda_sync()
        t0 = time.perf_counter()
        # hard-buffer segments are non-contiguous, so they cannot be merged.
        merge = self.replay_mode != "hard"
        obs_seqs, act_seqs = self._obs_buffer, self._act_buffer
        if merge:
            # Contiguous segments concatenate along time, which needs the same
            # episodes in every segment: under active-set planning a later
            # segment covers only the episodes still live, so earlier ones are
            # cut down to those (done is sticky -> the set only ever shrinks).
            obs_seqs, act_seqs = self._align_episodes(obs_seqs, act_seqs, self._episode_idx_buffer)
        step_losses = self.trainer.finetune(obs_seqs, act_seqs, merge=merge)
        if self.replay_mode == "hard":
            self._segment_scores = self.trainer.score_segments(self._obs_buffer, self._act_buffer)
        _cuda_sync()
        return {
            "adajepa/pred_loss": step_losses[-1] if step_losses else 0.0,
            "adajepa/step_losses": step_losses,
            "t_adajepa_s": time.perf_counter() - t0,
        }

    def _extract_segment(
        self, feedback: Feedback
    ) -> tuple[dict[Modality, torch.Tensor], torch.Tensor]:
        """Env-stride feedback frames -> frameskip stride: T + 1 frames aligned
        with the T executed fs actions."""
        executed = feedback.executed
        if executed is None:
            raise ValueError(
                "feedback.executed is required: adapt from an episode transition record"
            )
        num_frames = next(iter(feedback.obs.values())).shape[1]
        expected = executed.shape[1] * self.frameskip + 1
        if num_frames != expected:
            raise ValueError(
                f"feedback has {num_frames} env-stride frames for {executed.shape[1]} executed "
                f"fs actions at frameskip={self.frameskip}; expected {expected}"
            )
        obs_chunk = {
            key: np.asarray(value)[:, :: self.frameskip] for key, value in feedback.obs.items()
        }
        return self.preprocessor.transform_obs(obs_chunk), executed.detach().cpu()

    @staticmethod
    def _align_episodes(
        obs_seqs: list[dict[Modality, torch.Tensor]],
        act_seqs: list[torch.Tensor],
        idx_list: list[np.ndarray],
    ) -> tuple[list[dict[Modality, torch.Tensor]], list[torch.Tensor]]:
        """Restrict every segment to the episodes they all share (indices are
        sorted, as ``BatchEpisode.step`` emits them). No-op when the segments
        already agree."""
        idxs = [np.asarray(r) for r in idx_list]
        if all(np.array_equal(r, idxs[0]) for r in idxs[1:]):
            return obs_seqs, act_seqs
        common = idxs[0]
        for r in idxs[1:]:
            common = np.intersect1d(common, r)
        obs_out, act_out = [], []
        for obs, act, r in zip(obs_seqs, act_seqs, idxs, strict=True):
            pos = torch.as_tensor(np.searchsorted(r, common))
            obs_out.append({k: v[pos] for k, v in obs.items()})
            act_out.append(act[pos])
        return obs_out, act_out

    def _trim_buffer(self) -> None:
        """Prune the replay buffer in place, mirroring the trim the paper's
        planning loop applied before each finetune."""
        obs_buffer, act_buffer = self._obs_buffer, self._act_buffer
        idx_buffer = self._episode_idx_buffer
        scores = self._segment_scores
        if not self.replay_mode or len(obs_buffer) <= self.replay_size:
            return
        if self.replay_mode == "recent" or not scores:
            del obs_buffer[: -self.replay_size]
            del act_buffer[: -self.replay_size]
            del idx_buffer[: -self.replay_size]
            self._segment_scores = scores[-self.replay_size :]
            return
        # hard: keep top-N by previous scores; newest (unscored) segments always kept.
        scores = scores + [float("inf")] * (len(obs_buffer) - len(scores))
        top_idx = sorted(
            sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.replay_size]
        )
        obs_buffer[:] = [obs_buffer[i] for i in top_idx]
        act_buffer[:] = [act_buffer[i] for i in top_idx]
        idx_buffer[:] = [idx_buffer[i] for i in top_idx]
        self._segment_scores = [scores[i] for i in top_idx]
