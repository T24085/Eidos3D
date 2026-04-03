"""Train a baseline prompt-to-operation-sequence model for composite recipes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.composite_sequence_net import CompositeSequenceNet
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


def _create_dataloader(split: dict, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(split["token_ids"], dtype=torch.long),
        torch.tensor(split["lexical_features"], dtype=torch.float32),
        torch.tensor(split["op_sequences"], dtype=torch.long),
        torch.tensor(split["param_vectors"], dtype=torch.float32),
        torch.tensor(split["param_masks"], dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _run_epoch(model, dataloader, optimizer, sequence_criterion, param_loss_weight: float, train: bool) -> dict:
    device = next(model.parameters()).device
    model.train(mode=train)
    total_loss = 0.0
    total_sequence_loss = 0.0
    total_param_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    exact_sequences = 0
    total_param_abs_error = 0.0
    total_param_entries = 0.0

    for token_ids, lexical_features, op_targets, param_targets, param_masks in dataloader:
        token_ids = token_ids.to(device)
        lexical_features = lexical_features.to(device)
        op_targets = op_targets.to(device)
        param_targets = param_targets.to(device)
        param_masks = param_masks.to(device)
        with torch.set_grad_enabled(train):
            sequence_logits, param_predictions = model(token_ids, lexical_features=lexical_features)
            sequence_loss = sequence_criterion(sequence_logits.view(-1, sequence_logits.shape[-1]), op_targets.view(-1))
            param_predictions_flat = param_predictions.view(param_predictions.shape[0], -1)
            param_loss_unreduced = F.smooth_l1_loss(param_predictions_flat, param_targets, reduction="none")
            param_loss = (param_loss_unreduced * param_masks).sum() / param_masks.sum().clamp_min(1.0)
            loss = sequence_loss + (param_loss_weight * param_loss)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        predictions = sequence_logits.argmax(dim=-1)
        total_loss += float(loss.detach().cpu().item()) * token_ids.shape[0]
        total_sequence_loss += float(sequence_loss.detach().cpu().item()) * token_ids.shape[0]
        total_param_loss += float(param_loss.detach().cpu().item()) * token_ids.shape[0]
        total_tokens += int(op_targets.numel())
        correct_tokens += int((predictions == op_targets).sum().item())
        exact_sequences += int(torch.all(predictions == op_targets, dim=1).sum().item())
        total_param_abs_error += float((param_predictions_flat - param_targets).abs().mul(param_masks).sum().item())
        total_param_entries += float(param_masks.sum().item())

    sample_count = max(len(dataloader.dataset), 1)
    return {
        "loss": total_loss / sample_count,
        "sequence_loss": total_sequence_loss / sample_count,
        "param_loss": total_param_loss / sample_count,
        "token_accuracy": correct_tokens / max(total_tokens, 1),
        "exact_sequence_accuracy": exact_sequences / sample_count,
        "param_mae": total_param_abs_error / max(total_param_entries, 1.0),
    }


def train_composite_model(config_path: str | Path) -> dict:
    config = load_yaml_config(config_path)
    logger = configure_logging("outputs/logs/train_composite.log")
    set_global_seed(int(config.get("seed", 42)))

    artifact = torch.load(config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"), map_location="cpu")
    train_loader = _create_dataloader(artifact["train"], batch_size=int(config.get("batch_size", 16)), shuffle=True)
    val_loader = _create_dataloader(artifact["val"], batch_size=int(config.get("batch_size", 16)), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompositeSequenceNet(
        vocab_size=len(artifact["text_vocab"]["token_to_id"]),
        op_vocab_size=len(artifact["op_vocab"]),
        max_ops=int(artifact["max_ops"]),
        param_dim=len(artifact["composite_param_feature_order"]),
        embedding_dim=int(config.get("embedding_dim", 64)),
        hidden_size=int(config.get("hidden_size", 128)),
        lexical_feature_dim=int(artifact.get("lexical_feature_dim", 0)),
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    sequence_criterion = nn.CrossEntropyLoss()
    param_loss_weight = float(config.get("param_loss_weight", 1.0))

    best_exact = -1.0
    best_val_loss = float("inf")
    history: list[dict] = []
    checkpoint_path = Path(config.get("checkpoint_path", "outputs/models/composite_model.pt"))
    ensure_directory(checkpoint_path.parent)

    for epoch in range(1, int(config.get("epochs", 20)) + 1):
        train_metrics = _run_epoch(model, train_loader, optimizer, sequence_criterion, param_loss_weight, train=True)
        val_metrics = _run_epoch(model, val_loader, optimizer, sequence_criterion, param_loss_weight, train=False)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        logger.info(
            "Epoch %s | train loss %.4f | val loss %.4f | val token acc %.4f | val exact %.4f | val param mae %.4f",
            epoch,
            train_metrics["loss"],
            val_metrics["loss"],
            val_metrics["token_accuracy"],
            val_metrics["exact_sequence_accuracy"],
            val_metrics["param_mae"],
        )
        should_save = (
            val_metrics["exact_sequence_accuracy"] > best_exact
            or (
                val_metrics["exact_sequence_accuracy"] == best_exact
                and val_metrics["loss"] <= best_val_loss
            )
        )
        if should_save:
            best_exact = val_metrics["exact_sequence_accuracy"]
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {
                        "vocab_size": len(artifact["text_vocab"]["token_to_id"]),
                        "op_vocab_size": len(artifact["op_vocab"]),
                        "max_ops": int(artifact["max_ops"]),
                        "param_dim": len(artifact["composite_param_feature_order"]),
                        "embedding_dim": int(config.get("embedding_dim", 64)),
                        "hidden_size": int(config.get("hidden_size", 128)),
                        "lexical_feature_dim": int(artifact.get("lexical_feature_dim", 0)),
                    },
                    "artifact_metadata": {
                        "text_vocab": artifact["text_vocab"],
                        "op_vocab": artifact["op_vocab"],
                        "max_prompt_length": artifact["max_prompt_length"],
                        "composite_param_feature_order": artifact["composite_param_feature_order"],
                        "composite_param_stats": artifact["composite_param_stats"],
                    },
                    "best_val_exact_sequence_accuracy": best_exact,
                },
                checkpoint_path,
            )

    metrics_path = Path(config.get("metrics_path", "outputs/eval/composite_train_metrics.json"))
    ensure_directory(metrics_path.parent)
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"history": history, "checkpoint_path": checkpoint_path.as_posix(), "metrics_path": metrics_path.as_posix()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train composite prompt-to-operation model")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_composite_model(args.config)


if __name__ == "__main__":
    main()
