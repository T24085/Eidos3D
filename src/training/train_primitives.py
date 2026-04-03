"""Train the primitive prompt-to-parameter model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import optim

from src.models.losses import combined_loss
from src.models.primitive_param_net import PrimitiveParamNet
from src.preprocessing.param_normalizer import ParamNormalizer
from src.training.trainer_utils import compute_epoch_metrics, create_dataloader
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


def _run_epoch(model, dataloader, optimizer, alpha: float, train: bool):
    device = next(model.parameters()).device
    model.train(mode=train)

    total_loss = 0.0
    classification_loss_total = 0.0
    regression_loss_total = 0.0
    all_targets: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    all_param_targets: list[np.ndarray] = []
    all_param_predictions: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for token_ids, lexical_features, shape_targets, param_targets, param_masks in dataloader:
        token_ids = token_ids.to(device)
        lexical_features = lexical_features.to(device)
        shape_targets = shape_targets.to(device)
        param_targets = param_targets.to(device)
        param_masks = param_masks.to(device)

        with torch.set_grad_enabled(train):
            outputs = model(token_ids, lexical_features=lexical_features)
            losses = combined_loss(
                outputs["shape_logits"],
                shape_targets,
                outputs["param_vector_pred"],
                param_targets,
                param_masks,
                alpha=alpha,
            )
            if train:
                optimizer.zero_grad()
                losses["total"].backward()
                optimizer.step()

        batch_size = token_ids.shape[0]
        total_loss += float(losses["total"].detach().cpu().item()) * batch_size
        classification_loss_total += float(losses["classification"].detach().cpu().item()) * batch_size
        regression_loss_total += float(losses["regression"].detach().cpu().item()) * batch_size

        all_targets.append(shape_targets.detach().cpu().numpy())
        all_predictions.append(outputs["shape_logits"].argmax(dim=1).detach().cpu().numpy())
        all_param_targets.append(param_targets.detach().cpu().numpy())
        all_param_predictions.append(outputs["param_vector_pred"].detach().cpu().numpy())
        all_masks.append(param_masks.detach().cpu().numpy())

    return (
        total_loss,
        classification_loss_total,
        regression_loss_total,
        np.concatenate(all_targets) if all_targets else np.asarray([]),
        np.concatenate(all_predictions) if all_predictions else np.asarray([]),
        np.concatenate(all_param_targets) if all_param_targets else np.asarray([]),
        np.concatenate(all_param_predictions) if all_param_predictions else np.asarray([]),
        np.concatenate(all_masks) if all_masks else np.asarray([]),
    )


def train_model(config_path: str | Path) -> dict:
    config = load_yaml_config(config_path)
    logger = configure_logging("outputs/logs/train_primitives.log")
    set_global_seed(int(config.get("seed", 42)))

    artifact = torch.load(config.get("processed_dataset_path", "data/processed/primitive_dataset.pt"), map_location="cpu")
    train_loader = create_dataloader(artifact["train"], batch_size=int(config.get("batch_size", 32)), shuffle=True)
    val_loader = create_dataloader(artifact["val"], batch_size=int(config.get("batch_size", 32)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PrimitiveParamNet(
        vocab_size=len(artifact["vocab"]["token_to_id"]),
        embedding_dim=int(config.get("embedding_dim", 64)),
        hidden_size=int(config.get("hidden_size", 128)),
        lexical_feature_dim=int(artifact.get("lexical_feature_dim", 0)),
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    alpha = float(config.get("alpha", 1.0))
    normalizer = ParamNormalizer.from_artifact(artifact["normalization"])

    history: list[dict] = []
    best_accuracy = -1.0
    checkpoint_path = Path(config.get("checkpoint_path", "outputs/models/primitive_model.pt"))
    ensure_directory(checkpoint_path.parent)

    for epoch in range(1, int(config.get("epochs", 10)) + 1):
        train_stats = _run_epoch(model, train_loader, optimizer, alpha=alpha, train=True)
        val_stats = _run_epoch(model, val_loader, optimizer, alpha=alpha, train=False)

        train_metrics = compute_epoch_metrics(
            total_loss=train_stats[0],
            classification_loss=train_stats[1],
            regression_loss=train_stats[2],
            shape_targets=train_stats[3],
            shape_predictions=train_stats[4],
            param_targets=train_stats[5],
            param_predictions=train_stats[6],
            param_masks=train_stats[7],
            normalizer=normalizer,
        )
        val_metrics = compute_epoch_metrics(
            total_loss=val_stats[0],
            classification_loss=val_stats[1],
            regression_loss=val_stats[2],
            shape_targets=val_stats[3],
            shape_predictions=val_stats[4],
            param_targets=val_stats[5],
            param_predictions=val_stats[6],
            param_masks=val_stats[7],
            normalizer=normalizer,
        )

        epoch_record = {"epoch": epoch, "train": train_metrics.__dict__, "val": val_metrics.__dict__}
        history.append(epoch_record)
        logger.info(
            "Epoch %s | train loss %.4f | val loss %.4f | val acc %.4f | val rebuild %.4f",
            epoch,
            train_metrics.loss,
            val_metrics.loss,
            val_metrics.accuracy,
            val_metrics.valid_rebuild_rate,
        )

        if val_metrics.accuracy > best_accuracy:
            best_accuracy = val_metrics.accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {
                        "vocab_size": len(artifact["vocab"]["token_to_id"]),
                        "embedding_dim": int(config.get("embedding_dim", 64)),
                        "hidden_size": int(config.get("hidden_size", 128)),
                        "lexical_feature_dim": int(artifact.get("lexical_feature_dim", 0)),
                    },
                    "artifact_metadata": {
                        "vocab": artifact["vocab"],
                        "max_length": artifact["max_length"],
                        "normalization": artifact["normalization"],
                    },
                    "best_val_accuracy": best_accuracy,
                },
                checkpoint_path,
            )

    metrics_path = Path(config.get("metrics_path", "outputs/eval/train_metrics.json"))
    ensure_directory(metrics_path.parent)
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"history": history, "checkpoint_path": checkpoint_path.as_posix(), "metrics_path": metrics_path.as_posix()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train primitive prompt-to-shape model")
    parser.add_argument("--config", default="configs/train_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(args.config)


if __name__ == "__main__":
    main()
