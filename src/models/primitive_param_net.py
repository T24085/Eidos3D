"""Baseline primitive prompt-to-parameter network."""

from __future__ import annotations

import torch
from torch import nn

from src.models.prompt_encoder_net import PromptEncoderNet
from src.utils.constants import SHAPE_TYPES, SHARED_PARAM_ORDER


class PrimitiveParamNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_size: int = 128,
        lexical_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        self.prompt_encoder = PromptEncoderNet(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            lexical_feature_dim=lexical_feature_dim,
        )
        self.backbone = nn.Sequential(
            nn.Linear(self.prompt_encoder.output_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.shape_head = nn.Linear(hidden_size, len(SHAPE_TYPES))
        self.param_head = nn.Linear(hidden_size, len(SHARED_PARAM_ORDER))

    def forward(self, token_ids: torch.Tensor, lexical_features: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        prompt_features = self.prompt_encoder(token_ids, lexical_features=lexical_features)
        hidden = self.backbone(prompt_features)
        return {
            "shape_logits": self.shape_head(hidden),
            "param_vector_pred": self.param_head(hidden),
        }
