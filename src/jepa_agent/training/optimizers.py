"""Per-component optimizers for world-model training.

Four optimizers, keyed by component: the trainer steps each one only when its
component is trainable this epoch, and every state_dict is checkpointed (the
action/proprio optimizer covers both tokenizers in one parameter group).
"""

import itertools
from typing import Any

import torch

from jepa_agent.models.world_model import WorldModel

#: checkpoint keys, in step order
OPTIMIZER_KEYS = ("encoder", "predictor", "action_proprio", "decoder")


def build_optimizers(model: WorldModel, training_cfg: Any) -> dict[str, torch.optim.Optimizer]:
    """encoder Adam / predictor AdamW / action+proprio AdamW / decoder Adam."""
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
