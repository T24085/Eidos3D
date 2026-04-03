"""Prompt encoder used by the primitive baseline model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class PromptEncoderNet(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, lexical_feature_dim: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=embedding_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.lexical_feature_dim = lexical_feature_dim

    @property
    def output_dim(self) -> int:
        return self.embedding.embedding_dim * 2 + self.lexical_feature_dim

    def forward(self, token_ids: torch.Tensor, lexical_features: torch.Tensor | None = None) -> torch.Tensor:
        embeddings = self.embedding(token_ids)
        lengths = token_ids.ne(0).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        encoded = torch.cat([hidden[-2], hidden[-1]], dim=1)
        if lexical_features is not None:
            encoded = torch.cat([encoded, lexical_features], dim=1)
        return encoded
