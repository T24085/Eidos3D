"""Offline evaluation for the primitive model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.losses import combined_loss
from src.models.primitive_param_net import PrimitiveParamNet
from src.preprocessing.param_normalizer import ParamNormalizer
from src.training.trainer_utils import compute_epoch_metrics, create_dataloader
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def evaluate_model(config_path: str | Path) -> dict:
    config = load_yaml_config(config_path)
    logger = configure_logging("outputs/logs/evaluate.log")

    checkpoint = torch.load(config.get("checkpoint_path", "outputs/models/primitive_model.pt"), map_location="cpu")
    artifact = torch.load(config.get("processed_dataset_path", "data/processed/primitive_dataset.pt"), map_location="cpu")
    dataloader = create_dataloader(artifact["val"], batch_size=int(config.get("batch_size", 32)), shuffle=False)

    model = PrimitiveParamNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = ParamNormalizer.from_artifact(artifact["normalization"])
    alpha = float(config.get("alpha", 1.0))

    total_loss = 0.0
    classification_loss_total = 0.0
    regression_loss_total = 0.0
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    all_param_targets: list[np.ndarray] = []
    all_param_predictions: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    with torch.no_grad():
        for token_ids, lexical_features, shape_targets, param_targets, param_masks in dataloader:
            outputs = model(token_ids, lexical_features=lexical_features)
            losses = combined_loss(
                outputs["shape_logits"],
                shape_targets,
                outputs["param_vector_pred"],
                param_targets,
                param_masks,
                alpha=alpha,
            )
            batch_size = token_ids.shape[0]
            total_loss += float(losses["total"].item()) * batch_size
            classification_loss_total += float(losses["classification"].item()) * batch_size
            regression_loss_total += float(losses["regression"].item()) * batch_size
            all_targets.append(shape_targets.numpy())
            all_predictions.append(outputs["shape_logits"].argmax(dim=1).numpy())
            all_param_targets.append(param_targets.numpy())
            all_param_predictions.append(outputs["param_vector_pred"].numpy())
            all_masks.append(param_masks.numpy())

    metrics = compute_epoch_metrics(
        total_loss=total_loss,
        classification_loss=classification_loss_total,
        regression_loss=regression_loss_total,
        shape_targets=np.concatenate(all_targets) if all_targets else np.asarray([]),
        shape_predictions=np.concatenate(all_predictions) if all_predictions else np.asarray([]),
        param_targets=np.concatenate(all_param_targets) if all_param_targets else np.asarray([]),
        param_predictions=np.concatenate(all_param_predictions) if all_param_predictions else np.asarray([]),
        param_masks=np.concatenate(all_masks) if all_masks else np.asarray([]),
        normalizer=normalizer,
    )

    metrics_payload = metrics.__dict__
    metrics_path = Path("outputs/eval/evaluation_metrics.json")
    ensure_directory(metrics_path.parent)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Saved evaluation metrics to %s", metrics_path)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate primitive model")
    parser.add_argument("--config", default="configs/train_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_model(args.config)


if __name__ == "__main__":
    main()
