"""The composed TD-MPC2 model: a swappable encoder + latent dynamics, with
goal-conditioned reward/Q/policy heads built over the SimNorm latent.

The encoder and predictor are swappable components (config groups
``tdmpc2/encoder`` and ``tdmpc2/predictor``; see
:mod:`jepa_agent.models.tdmpc2.encoders` and
:class:`~jepa_agent.models.predictors.MLPPredictor`). The heads follow Hansen et al.,
"TD-MPC2" (ICLR 2024): reward and an EMA-target Q ensemble trained by discrete
regression over symlog-spaced bins, and a squashed-Gaussian policy prior.

Adaptations for this repo:

- Reward, Q, and the policy condition on a goal latent ``z_g`` — the training
  protocol is goal-conditioned (:mod:`jepa_agent.training.train_tdmpc2`).
- One latent step = one frameskip action. The model works in its own action
  units, normalized fs actions divided by ``action_scale``; the policy and planner
  bound them to ``action_bound``. The training config uses ``action_bound=1``,
  ``action_scale=3`` (the original's [-1, 1] range); the constructor defaults
  (3, 1: no rescaling) keep checkpoints that predate ``action_scale`` loading as trained.
- The model is a :class:`~jepa_agent.models.base.WorldModel` (``encode`` +
  ``encoder.split``, ``rollout``, ``heads`` / ``decode``, ``num_hist``), so
  evaluators and representation probes treat it like any world model. The
  decoder is an optional head (config node ``heads.decoder``, a ``model/head``
  recipe): a *single-token* pixel decoder over the flat latent that never
  trains with the model — it is fitted afterwards on frozen latents
  (:mod:`jepa_agent.training.train_decoder`) purely to visualize imagined
  rollouts.
"""

import copy
import math
from collections.abc import Mapping
from typing import Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from jepa_agent.models.base import Head, Modality, Predictor, WorldModel
from jepa_agent.models.build import build_head
from jepa_agent.models.encoders import IdentityEmbedding
from jepa_agent.models.layers import mlp, weight_init
from jepa_agent.models.tdmpc2.encoders import TDMPC2Encoder
from jepa_agent.models.tdmpc2.math import expected_value


class TDMPC2(WorldModel):
    """Composed encoder + latent dynamics, with goal-conditioned
    reward/Q/policy heads built over the latent.

    The encoder and predictor are swappable components (config groups
    ``tdmpc2/encoder`` and ``tdmpc2/predictor``; defaults = the original
    design). The encoder is :class:`~jepa_agent.models.tdmpc2.encoders.TDMPC2Encoder`,
    a repo :class:`~jepa_agent.models.base.Encoder` over pixels only emitting one
    SimNorm token per frame, ``(B, T, 1, latent_dim)``; the
    dynamics and value heads consume it flattened. The predictor is a one-step
    :class:`~jepa_agent.models.predictors.MLPPredictor` over that token and one
    action token (the fs action divided by ``action_scale`` by the identity
    tokenizer), in the model's normalized latent space; :meth:`next` is its flat
    per-step form for the trainer and MPPI, taking actions already in model units.
    ``heads``
    are named readouts over the one-token latent view ``encoder.split(z)``; the
    only one shipped is the ``decoder`` probe, a
    :class:`~jepa_agent.models.base.Decoder` giving ``(B, T, 3, H, W)`` frames.
    """

    encoder: TDMPC2Encoder

    def __init__(
        self,
        encoder: TDMPC2Encoder,
        predictor: Predictor,
        *,
        action_dim: int,
        heads: Mapping[str, Head] | None = None,
        latent_dim: int = 512,
        mlp_dim: int = 512,
        num_bins: int = 101,
        vmin: float = -10.0,
        vmax: float = 10.0,
        num_q: int = 5,
        q_dropout: float = 0.01,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        action_bound: float = 3.0,
        action_scale: float = 1.0,
        tau: float = 0.01,
    ) -> None:
        # named heads: the decoder probe is the only one, absent unless fitted afterwards
        super().__init__(heads)
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.num_bins = num_bins
        self.vmin, self.vmax = vmin, vmax
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.action_bound = action_bound
        #: model units = normalized fs actions / action_scale. The trainer and MPPI
        #: convert at their boundaries; ``predict`` / ``rollout`` take raw fs actions
        #: and convert through ``action_encoder``. With ``action_bound=1`` and
        #: ``action_scale=3`` the model works in the original's [-1, 1] range.
        self.action_scale = action_scale
        self.tau = tau

        self.encoder = encoder
        # actions enter the predictor as one token, scaled into model units
        self.predictor = predictor
        self.action_encoder = IdentityEmbedding(
            action_dim, modality=Modality.ACTION, scale=action_scale
        )
        # goal-conditioned heads: inputs carry the goal latent z_g
        self.reward_head = mlp(2 * latent_dim + action_dim, mlp_dim, num_bins)
        self.qs = nn.ModuleList(
            [
                mlp(2 * latent_dim + action_dim, mlp_dim, num_bins, dropout=q_dropout)
                for _ in range(num_q)
            ]
        )
        self.policy = mlp(2 * latent_dim, mlp_dim, 2 * action_dim)
        # the original init: truncated-normal linears (swappable components own
        # their init), then zero the reward/Q output weights so the initial
        # predictions are uniform over bins
        for module in (self.reward_head, *self.qs, self.policy):
            module.apply(weight_init)
        for head in (self.reward_head, *self.qs):
            last = head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
        # eval mode from construction: the copy would inherit the online heads' train
        # mode, and a TD target computed before the first train()/eval() call would see
        # Q dropout; train() below keeps the invariant afterwards
        self.target_qs = copy.deepcopy(self.qs).requires_grad_(False).eval()

        #: world-model consumer surface: single-frame conditioning
        self.num_hist, self.num_pred = predictor.num_hist, predictor.num_pred

    def train(self, mode: bool = True) -> "TDMPC2":
        """As the original's ``WorldModel.train``: the target Q ensemble stays in eval
        mode, so TD targets never see Q dropout."""
        super().train(mode)
        self.target_qs.eval()
        return self

    # -- dynamics and heads ----------------------------------------------------

    def next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """One flat latent step for the trainer and MPPI: (B, L), (B, action_dim)
        -> (B, L). ``action`` is in model units (already divided by
        ``action_scale``), so it goes to the predictor as the action token directly;
        :meth:`predict` / :meth:`rollout` take raw fs actions instead."""
        return self.predictor(z[:, None, None], action[:, None, None])[:, 0, 0]

    def reward_logits(
        self, z: torch.Tensor, action: torch.Tensor, z_goal: torch.Tensor
    ) -> torch.Tensor:
        return self.reward_head(torch.cat([z, action, z_goal], dim=-1))

    def reward_value(
        self, z: torch.Tensor, action: torch.Tensor, z_goal: torch.Tensor
    ) -> torch.Tensor:
        return expected_value(
            self.reward_logits(z, action, z_goal), self.num_bins, self.vmin, self.vmax
        )

    def q_logits(
        self, z: torch.Tensor, action: torch.Tensor, z_goal: torch.Tensor, target: bool = False
    ) -> torch.Tensor:
        """All heads' bin logits, stacked: (num_q, B, num_bins)."""
        heads = self.target_qs if target else self.qs
        x = torch.cat([z, action, z_goal], dim=-1)
        return torch.stack([head(x) for head in heads])

    def q_value(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        z_goal: torch.Tensor,
        target: bool = False,
        reduce: str = "min",
    ) -> torch.Tensor:
        """Value from two randomly subsampled heads, reduced by min or mean."""
        heads = self.target_qs if target else self.qs
        idx = torch.randperm(len(heads))[:2]
        x = torch.cat([z, action, z_goal], dim=-1)
        values = torch.stack(
            [expected_value(heads[i](x), self.num_bins, self.vmin, self.vmax) for i in idx]
        )
        if reduce == "min":
            return values.min(dim=0).values
        if reduce == "mean":
            return values.mean(dim=0)
        raise ValueError(f"Unknown reduce {reduce!r}; expected 'min' or 'mean'")

    def pi(
        self, z: torch.Tensor, z_goal: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Squashed-Gaussian policy prior: (sampled action, info), actions in
        [-action_bound, action_bound]. ``info`` carries the deterministic
        ``mean`` action, the sample's ``log_prob``, and ``scaled_entropy`` —
        the original's entropy bonus (pre-squash entropy scaled by the action
        dim)."""
        mu, log_std = self.policy(torch.cat([z, z_goal], dim=-1)).chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(log_std) + 1
        )
        eps = torch.randn_like(mu)
        gaussian_log_prob = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        squashed = torch.tanh(mu + eps * log_std.exp())
        # tanh squash correction, including the action_bound scale
        log_prob = gaussian_log_prob - torch.log(
            self.action_bound * (1 - squashed.pow(2)) + 1e-6
        ).sum(-1)
        info = {
            "mean": torch.tanh(mu) * self.action_bound,
            "log_prob": log_prob,
            "scaled_entropy": -gaussian_log_prob * self.action_dim,
        }
        return squashed * self.action_bound, info

    @torch.no_grad()
    def soft_update_target(self) -> None:
        """EMA update of the target Q ensemble."""
        for param, target in zip(self.qs.parameters(), self.target_qs.parameters(), strict=True):
            target.lerp_(param, self.tau)


def build_tdmpc2(config: DictConfig | dict[str, Any], action_dim: int, proprio_dim: int) -> TDMPC2:
    """Build from a resolved ``model`` config node + raw data dims (the
    checkpoint builder signature).

    The ``encoder`` and ``predictor`` sub-nodes are hydra-instantiated with the
    derived quantities injected — the encoder receives ``latent_dim`` and
    ``simnorm_dim`` (its trunk recipe carries ``image_size``); the predictor
    receives ``num_tokens``, ``dim`` and ``action_emb_dim`` like every
    predictor (the identity tokenizer keeps the action width, it only rescales
    by ``action_scale``); ``heads`` nodes
    (``model/head`` recipes by name) go through the shared head factory, which
    sizes a decoder from the encoder's ``emb_dim`` (= ``latent_dim``) and checks
    that it reads the encoder's tokens, as when the decoder probe fitted it — so
    component configs carry only their own hyperparameters. Every remaining key
    is a :class:`TDMPC2` hyperparameter, forwarded as-is so the model signature
    stays the single source of their defaults.

    ``config`` may be a ``DictConfig`` (as stored in a checkpoint) or a plain
    dict; a ``DictConfig`` is resolved to a plain dict up front. ``proprio_dim``
    is the checkpoint builder's signature: TD-MPC2 sees pixels only and ignores it.
    """
    if isinstance(config, DictConfig):
        config = cast("dict[str, Any]", OmegaConf.to_container(config, resolve=True))
    latent_dim = config.get("latent_dim", 512)
    simnorm_dim = config.get("simnorm_dim", 8)
    encoder = hydra.utils.instantiate(
        config["encoder"], latent_dim=latent_dim, simnorm_dim=simnorm_dim
    )
    predictor = hydra.utils.instantiate(
        config["predictor"],
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=action_dim,
    )
    heads = {
        name: build_head(
            head_cfg,
            emb_dim=encoder.emb_dim,
            encoder_cfg=config["encoder"],
            visual=encoder,
            action_dim=action_dim,
        )
        for name, head_cfg in (config.get("heads") or {}).items()
        if head_cfg and "_target_" in head_cfg  # model/head@...=none composes to an empty node
    }
    # Keys consumed above to wire the swappable components; every other key is
    # a TDMPC2 hyperparameter (the model signature owns their defaults).
    wiring = {"name", "image_size", "simnorm_dim", "encoder", "predictor", "heads"}
    hparams: dict[str, Any] = {key: config[key] for key in config if key not in wiring}
    return TDMPC2(encoder, predictor, action_dim=action_dim, heads=heads, **hparams)
