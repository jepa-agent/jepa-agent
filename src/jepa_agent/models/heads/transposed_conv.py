"""Transposed-convolution decoder for single-token latents."""

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from jepa_agent.models.base import Decoder, Modality


def _initialize_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Conv2d | nn.ConvTranspose2d):
        nn.init.kaiming_uniform_(m.weight.data, nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight.data)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class TransposedConvDecoder(Decoder):
    def __init__(
        self,
        observation_shape: Sequence[int] = (3, 224, 224),
        emb_dim: int = 512,
        depth: int = 32,
        kernel_size: int = 5,
        stride: int = 3,
        trainable: bool = True,
    ) -> None:
        super().__init__(trainable=trainable)
        self.observation_shape = tuple(observation_shape)
        self.depth = depth
        self.kernel_size = kernel_size
        self.stride = stride
        self.emb_dim = emb_dim

        self.network = nn.Sequential(
            nn.Linear(emb_dim, self.depth * 32),
            nn.Unflatten(1, (self.depth * 32, 1)),
            nn.Unflatten(2, (1, 1)),
            nn.ConvTranspose2d(self.depth * 32, self.depth * 8, kernel_size, stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(self.depth * 8, self.depth * 4, kernel_size, stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(self.depth * 4, self.depth * 2, kernel_size, stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(self.depth * 2, self.depth * 1, kernel_size, stride, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(
                self.depth * 1, self.observation_shape[0], kernel_size, stride, padding=1
            ),
            nn.Upsample(
                size=(self.observation_shape[1], self.observation_shape[2]),
                mode="bilinear",
                align_corners=False,
            ),
        )
        self.network.apply(_initialize_weights)

    def check_tokens(self, num_tokens: int) -> None:
        if num_tokens != 1:
            raise ValueError(
                f"TransposedConvDecoder decodes one token per frame, got {num_tokens}; a token "
                "grid takes a grid decoder such as VQVAEDecoder"
            )

    def forward(self, z: Mapping[Modality, torch.Tensor]) -> torch.Tensor:
        """visual (b, t, 1, emb_dim) -> (b, t, 3, H, W)."""
        tokens = z[Modality.VISUAL]
        self.check_tokens(tokens.shape[2])
        b, t = tokens.shape[:2]
        x = self.network(tokens.reshape(-1, self.emb_dim))
        return x.reshape(b, t, *self.observation_shape)
