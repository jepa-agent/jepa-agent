"""Latent world model: visual/action/proprio encoders + predictor + decoder composition.

Loss structure (see ``forward``):

- 1-step latent prediction MSE on visual+proprio dims
  (:mod:`jepa_agent.training.losses.prediction`), with targets built by a
  swappable :class:`~jepa_agent.training.losses.targets.TargetStrategy`.
- A dict of :class:`~jepa_agent.training.losses.regularizers.Regularizer` terms.
- Decoder reconstruction on **detached** latents, so reconstruction never shapes
  the representation. The prediction-branch decoder loss is logged but NOT part
  of the total; only the reconstruction branch trains the decoder.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from einops import rearrange
from torch import nn
from torchvision import transforms

from jepa_agent.models.conditioning import ActionConditioner
from jepa_agent.training.losses.prediction import prediction_loss
from jepa_agent.training.losses.regularizers import LossContext, Regularizer
from jepa_agent.training.losses.targets import TargetStrategy

log = logging.getLogger(__name__)

_DECODER_SCALE = 16  # spatial stride of the VQVAE decoder's token grid


@dataclass
class JEPAWorldModelOutput:
    z_pred: torch.Tensor | None
    """(b, num_hist, p, d) predicted latents; None without a predictor."""

    visual_pred: torch.Tensor | None
    """Decoded predictions (logged only); None without an active decoder."""

    visual_recon: torch.Tensor | None
    """Decoded reconstructions of the encoder latents."""

    loss: torch.Tensor
    loss_components: dict[str, torch.Tensor]


class JEPAWorldModel(nn.Module):
    def __init__(
        self,
        *,
        image_size: int,
        num_hist: int,
        num_pred: int,
        encoder: nn.Module,
        proprio_encoder: nn.Module | None,
        action_encoder: nn.Module,
        predictor: nn.Module | None,
        decoder: nn.Module | None,
        conditioner: ActionConditioner,
        target: TargetStrategy,
        regularizers: Mapping[str, Regularizer] | None = None,
        train_encoder: bool = True,
        train_predictor: bool = False,
        train_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.encoder = encoder
        self.proprio_encoder = proprio_encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.decoder = decoder
        self.conditioner = conditioner
        self.target = target
        self.regularizers = nn.ModuleDict(dict(regularizers or {}))
        self.train_encoder = train_encoder
        self.train_predictor = train_predictor
        self.train_decoder = train_decoder

        # Patch-grid encoders get resized input so their token grid matches the
        # decoder's stride-16 grid; others pass through unchanged.
        patch_size = getattr(encoder, "patch_size", None)
        if patch_size is not None:
            num_side_patches = image_size // _DECODER_SCALE
            self.encoder_image_size = num_side_patches * patch_size
            self.encoder_transform = transforms.Compose(
                [transforms.Resize(self.encoder_image_size, antialias=True)]
            )
        else:
            self.encoder_transform = lambda x: x

        self.decoder_criterion = nn.MSELoss()
        self.decoder_latent_loss_weight = 0.25
        self.emb_criterion = nn.MSELoss()

        log.info("conditioner: %s", type(conditioner).__name__)
        log.info("target strategy: %s", type(target).__name__)
        log.info("regularizers: %s", list(self.regularizers) or "none")

    # Convenience views of the conditioner geometry (used across planning/TTA).
    @property
    def proprio_dim(self) -> int:
        return self.conditioner.proprio_dim

    @property
    def action_dim(self) -> int:
        return self.conditioner.action_dim

    def encode(self, obs: dict[str, torch.Tensor], act: torch.Tensor) -> torch.Tensor:
        """obs {"visual","proprio"} + actions -> z (b, num_frames, p, d)."""
        z_dct = self.encode_obs(obs)
        act_emb = self.encode_act(act)
        visual = z_dct["visual"]
        assert visual is not None
        return self.conditioner.concat(visual, z_dct["proprio"], act_emb)

    def encode_act(self, act: torch.Tensor) -> torch.Tensor:
        return self.action_encoder(act)

    def encode_proprio(self, proprio: torch.Tensor) -> torch.Tensor | None:
        if self.proprio_encoder is None:
            return None
        return self.proprio_encoder(proprio)

    def encode_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        """obs dict (b, t, 3, H, W) -> {"visual": (b, t, p, d), "proprio": (b, t, d_p)}."""
        visual = obs["visual"]
        b = visual.shape[0]
        visual = rearrange(visual, "b t ... -> (b t) ...")
        visual = self.encoder_transform(visual)
        visual_embs = self.encoder(visual)
        visual_embs = rearrange(visual_embs, "(b t) p d -> b t p d", b=b)

        proprio_emb = self.encode_proprio(obs["proprio"]) if "proprio" in obs else None
        return {"visual": visual_embs, "proprio": proprio_emb}

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        """(b, num_hist, p, d) -> (b, num_hist, p, d), causally shifted by one step."""
        assert self.predictor is not None
        T = z.shape[1]
        sized_for = getattr(self.predictor, "num_patches", None)
        if sized_for is not None and z.shape[2] != sized_for:
            raise ValueError(
                f"Predictor was sized for {sized_for} tokens/frame but received "
                f"{z.shape[2]}: the encoder's build-time latent_ndim disagrees with "
                "its runtime output, so the causal mask and positional embeddings "
                "would silently degenerate (e.g. a pooling projector whose encoder "
                "reports a full patch grid)."
            )
        z = rearrange(z, "b t p d -> b (t p) d")
        z = self.predictor(z)
        return rearrange(z, "b (t p) d -> b t p d", t=T)

    def decode(self, z: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Full latents -> decoded obs dict + vq diff."""
        z_obs, _ = self.conditioner.separate(z)
        return self.decode_obs(z_obs)

    def decode_obs(
        self, z_obs: Mapping[str, torch.Tensor | None]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        assert self.decoder is not None
        z_visual = z_obs["visual"]
        assert z_visual is not None
        num_frames = z_visual.shape[1]
        visual, diff = self.decoder(z_visual)  # (b*t, 3, H, W)
        visual = rearrange(visual, "(b t) c h w -> b t c h w", t=num_frames)
        # no proprio decoder; the key may be absent entirely under proprio ablation
        obs = {"visual": visual, "proprio": z_obs.get("proprio")}
        return obs, diff

    # Legacy-shaped accessors, delegating to the conditioner.
    def separate_emb(self, z: torch.Tensor) -> tuple[dict[str, torch.Tensor | None], torch.Tensor]:
        return self.conditioner.separate(z)

    def visual_only(self, z: torch.Tensor) -> torch.Tensor:
        return self.conditioner.visual(z)

    def visual_prop(self, z: torch.Tensor) -> torch.Tensor:
        return self.conditioner.visual_proprio(z)

    def replace_actions_from_z(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.conditioner.replace_actions(z, self.encode_act(act))

    def forward(self, obs: dict[str, torch.Tensor], act: torch.Tensor) -> JEPAWorldModelOutput:
        """obs: (b, num_hist + num_pred, ...) frames; act aligned per frame."""
        components: dict[str, torch.Tensor] = {}
        decoder_enabled = self.decoder is not None and self.train_decoder
        z = self.encode(obs, act)
        loss = z.new_zeros(())

        z_pred: torch.Tensor | None = None
        visual_pred: torch.Tensor | None = None
        if self.predictor is not None:
            z_pred = self.predict(z[:, : self.num_hist, :, :])
            visual_pred = self._decode_predictions(z_pred, obs, components, decoder_enabled)

            z_tgt = self.target.build_targets(self, obs, act, z)
            pred = prediction_loss(z_pred, z_tgt, self.conditioner)
            loss = loss + pred.total
            components["z_loss"] = pred.total
            components["z_visual_loss"] = pred.visual
            components["z_proprio_loss"] = pred.proprio

            # Regularizers only apply when a predictor exists. This mirrors the
            # original training code; decoder-only runs are unregularized.
            ctx = LossContext(
                z=z, z_pred=z_pred, z_tgt=z_tgt, conditioner=self.conditioner, model=self
            )
            for name, regularizer in self.regularizers.items():
                out = regularizer(ctx)
                loss = loss + out.loss
                for key, value in out.logs.items():
                    components[f"{name}_{key}"] = value
                components[f"{name}_loss_scaled"] = out.loss

        visual_recon = self._decode_reconstruction(z, obs, components, decoder_enabled)
        if decoder_enabled:
            loss = loss + components["decoder_loss_reconstructed"]

        components["loss"] = loss
        return JEPAWorldModelOutput(
            z_pred=z_pred,
            visual_pred=visual_pred,
            visual_recon=visual_recon,
            loss=loss,
            loss_components=components,
        )

    def _decode_predictions(
        self,
        z_pred: torch.Tensor,
        obs: dict[str, torch.Tensor],
        components: dict[str, torch.Tensor],
        decoder_enabled: bool,
    ) -> torch.Tensor | None:
        """Decode predicted latents for monitoring. Detached, and the resulting
        loss is logged only — it never joins the total loss."""
        if not decoder_enabled:
            return None
        visual_tgt = obs["visual"][:, self.num_pred :, ...]
        obs_pred, diff_pred = self.decode(z_pred.detach())
        visual_pred = obs_pred["visual"]
        recon_loss_pred = self.decoder_criterion(visual_pred, visual_tgt)
        decoder_loss_pred = recon_loss_pred + self.decoder_latent_loss_weight * diff_pred
        components["decoder_recon_loss_pred"] = recon_loss_pred
        components["decoder_vq_loss_pred"] = diff_pred
        components["decoder_loss_pred"] = decoder_loss_pred
        return visual_pred

    def _decode_reconstruction(
        self,
        z: torch.Tensor,
        obs: dict[str, torch.Tensor],
        components: dict[str, torch.Tensor],
        decoder_enabled: bool,
    ) -> torch.Tensor | None:
        """Reconstruction branch on detached latents: trains only the decoder."""
        if not decoder_enabled:
            return None
        obs_recon, diff_recon = self.decode(z.detach())
        visual_recon = obs_recon["visual"]
        recon_loss = self.decoder_criterion(visual_recon, obs["visual"])
        decoder_loss = recon_loss + self.decoder_latent_loss_weight * diff_recon
        components["decoder_recon_loss_reconstructed"] = recon_loss
        components["decoder_vq_loss_reconstructed"] = diff_recon
        components["decoder_loss_reconstructed"] = decoder_loss
        return visual_recon

    def rollout(
        self, obs_0: dict[str, torch.Tensor], act: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor | None], torch.Tensor]:
        """Autoregressive latent rollout.

        obs_0: (b, n, ...) initial frames; act: (b, n + t, action_dim).
        Returns the separated obs embeddings and the full latents (t + n + 1 frames).
        """
        num_obs_init = obs_0["visual"].shape[1]
        act_0 = act[:, :num_obs_init]
        action = act[:, num_obs_init:]
        z = self.encode(obs_0, act_0)
        t = 0
        inc = 1
        while t < action.shape[1]:
            z_pred = self.predict(z[:, -self.num_hist :])
            z_new = z_pred[:, -inc:, ...]
            z_new = self.replace_actions_from_z(z_new, action[:, t : t + inc, :])
            z = torch.cat([z, z_new], dim=1)
            t += inc

        z_pred = self.predict(z[:, -self.num_hist :])
        z_new = z_pred[:, -1:, ...]  # take only the next prediction
        z = torch.cat([z, z_new], dim=1)
        z_obses, _ = self.conditioner.separate(z)
        return z_obses, z
