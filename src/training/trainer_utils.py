"""Training and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import rebuild_primitive_from_vector
from src.preprocessing.param_normalizer import ParamNormalizer
from src.utils.constants import INDEX_TO_SHAPE_TYPE


@dataclass
class EpochMetrics:
    loss: float
    classification_loss: float
    regression_loss: float
    accuracy: float
    param_mae: float
    valid_rebuild_rate: float
    per_shape_mae: dict[str, float]


def create_dataloader(split_payload: dict, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(split_payload["token_ids"], dtype=torch.long),
        torch.tensor(split_payload["lexical_features"], dtype=torch.float32),
        torch.tensor(split_payload["shape_indices"], dtype=torch.long),
        torch.tensor(split_payload["param_vectors"], dtype=torch.float32),
        torch.tensor(split_payload["param_masks"], dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def compute_epoch_metrics(
    *,
    total_loss: float,
    classification_loss: float,
    regression_loss: float,
    shape_targets: np.ndarray,
    shape_predictions: np.ndarray,
    param_targets: np.ndarray,
    param_predictions: np.ndarray,
    param_masks: np.ndarray,
    normalizer: ParamNormalizer,
) -> EpochMetrics:
    accuracy = float((shape_predictions == shape_targets).mean()) if len(shape_targets) else 0.0
    absolute_diff = np.abs(param_predictions - param_targets) * param_masks
    denominator = np.maximum(param_masks.sum(), 1.0)
    param_mae = float(absolute_diff.sum() / denominator)

    decoded_predictions = normalizer.inverse_transform(param_predictions)
    valid_count = 0
    for shape_index, param_vector in zip(shape_predictions, decoded_predictions, strict=True):
        shape_type = INDEX_TO_SHAPE_TYPE[int(shape_index)]
        try:
            rebuilt = rebuild_primitive_from_vector(shape_type, param_vector.tolist())
            if validate_mesh(rebuilt.mesh).valid:
                valid_count += 1
        except Exception:
            continue

    per_shape_mae: dict[str, float] = {}
    for shape_index, shape_type in INDEX_TO_SHAPE_TYPE.items():
        shape_mask = shape_targets == shape_index
        if not shape_mask.any():
            continue
        shape_diff = absolute_diff[shape_mask]
        shape_param_mask = param_masks[shape_mask]
        per_shape_mae[shape_type] = float(shape_diff.sum() / np.maximum(shape_param_mask.sum(), 1.0))

    sample_count = max(len(shape_targets), 1)
    return EpochMetrics(
        loss=total_loss / sample_count,
        classification_loss=classification_loss / sample_count,
        regression_loss=regression_loss / sample_count,
        accuracy=accuracy,
        param_mae=param_mae,
        valid_rebuild_rate=float(valid_count / sample_count),
        per_shape_mae=per_shape_mae,
    )
