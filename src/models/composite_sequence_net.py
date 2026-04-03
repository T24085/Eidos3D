"""Baseline prompt-to-operation-sequence model for composite recipes."""

from __future__ import annotations

import torch
from torch import nn


class CompositeSequenceNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        op_vocab_size: int,
        max_ops: int,
        param_dim: int,
        embedding_dim: int = 64,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.max_ops = max_ops
        self.op_vocab_size = op_vocab_size
        self.param_dim = param_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.backbone = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.sequence_head = nn.Linear(hidden_size, max_ops * op_vocab_size)
        self.param_head = nn.Linear(hidden_size, max_ops * param_dim)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)
        _, hidden = self.encoder(embedded)
        features = torch.cat([hidden[-2], hidden[-1]], dim=1)
        hidden_features = self.backbone(features)
        sequence_logits = self.sequence_head(hidden_features).view(token_ids.shape[0], self.max_ops, self.op_vocab_size)
        param_vector = self.param_head(hidden_features).view(token_ids.shape[0], self.max_ops, self.param_dim)
        return sequence_logits, param_vector
