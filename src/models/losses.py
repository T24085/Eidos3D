"""Loss functions for primitive prediction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def shape_classification_loss(shape_logits: torch.Tensor, shape_targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(shape_logits, shape_targets)


def masked_param_regression_loss(
    predicted_params: torch.Tensor,
    target_params: torch.Tensor,
    param_mask: torch.Tensor,
) -> torch.Tensor:
    masked_diff = (predicted_params - target_params) ** 2 * param_mask
    denominator = param_mask.sum().clamp(min=1.0)
    return masked_diff.sum() / denominator


def combined_loss(
    shape_logits: torch.Tensor,
    shape_targets: torch.Tensor,
    predicted_params: torch.Tensor,
    target_params: torch.Tensor,
    param_mask: torch.Tensor,
    alpha: float = 1.0,
) -> dict[str, torch.Tensor]:
    classification = shape_classification_loss(shape_logits, shape_targets)
    regression = masked_param_regression_loss(predicted_params, target_params, param_mask)
    total = classification + alpha * regression
    return {
        "total": total,
        "classification": classification,
        "regression": regression,
    }
