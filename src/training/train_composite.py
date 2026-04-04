"""Train a baseline prompt-to-operation-sequence model for composite recipes."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src.models.composite_sequence_net import CompositeSequenceNet
from src.preprocessing.composite_structure_codec import (
    COMPOSITE_STRUCTURE_GEOMETRIC_FEATURES,
)
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


def _build_checkpoint_payload(
    *,
    model: CompositeSequenceNet,
    artifact: dict,
    config: dict,
    recipe_vocab_size: int,
    recipe_embedding_dim: int,
    structure_dim: int,
    best_exact: float,
) -> dict:
    return {
        "model_state": copy.deepcopy(model.state_dict()),
        "model_config": {
            "vocab_size": len(artifact["text_vocab"]["token_to_id"]),
            "op_vocab_size": len(artifact["op_vocab"]),
            "max_ops": int(artifact["max_ops"]),
            "param_dim": len(artifact["composite_param_feature_order"]),
            "embedding_dim": int(config.get("embedding_dim", 64)),
            "hidden_size": int(config.get("hidden_size", 128)),
            "lexical_feature_dim": int(artifact.get("lexical_feature_dim", 0)),
            "recipe_vocab_size": recipe_vocab_size,
            "recipe_embedding_dim": recipe_embedding_dim,
            "structure_dim": structure_dim,
        },
        "artifact_metadata": {
            "text_vocab": artifact["text_vocab"],
            "op_vocab": artifact["op_vocab"],
            "recipe_vocab": artifact["recipe_vocab"],
            "max_prompt_length": artifact["max_prompt_length"],
            "composite_param_feature_order": artifact["composite_param_feature_order"],
            "composite_param_stats": artifact["composite_param_stats"],
            "composite_structure_feature_order": artifact.get("composite_structure_feature_order", []),
            "composite_structure_stats": artifact.get("composite_structure_stats", {}),
        },
        "lexical_feature_dim": int(artifact.get("lexical_feature_dim", 0)),
        "best_val_exact_sequence_accuracy": best_exact,
    }


def _create_dataloader(split: dict, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(split["token_ids"], dtype=torch.long),
        torch.tensor(split["lexical_features"], dtype=torch.float32),
        torch.tensor(split["op_sequences"], dtype=torch.long),
        torch.tensor(split["param_vectors"], dtype=torch.float32),
        torch.tensor(split["param_masks"], dtype=torch.float32),
        torch.tensor(split["structure_vectors"], dtype=torch.float32),
        torch.tensor(split["structure_masks"], dtype=torch.float32),
        torch.tensor(split["recipe_indices"], dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _build_param_feature_weights(artifact: dict, config: dict) -> torch.Tensor:
    feature_order = artifact["composite_param_feature_order"]
    max_ops = int(artifact["max_ops"])
    shape_weight = float(config.get("shape_param_feature_weight", 1.0))
    scale_weight = float(config.get("scale_param_feature_weight", 1.1))
    transform_weight = float(config.get("transform_param_feature_weight", 1.35))

    per_feature = []
    for field_name in feature_order:
        if field_name in {"sx", "sy", "sz"}:
            per_feature.append(scale_weight)
        elif field_name in {"x", "y", "z"}:
            per_feature.append(transform_weight)
        else:
            per_feature.append(shape_weight)
    return torch.tensor(per_feature * max_ops, dtype=torch.float32)


def _build_structure_feature_weights(artifact: dict, config: dict) -> torch.Tensor:
    feature_order = artifact.get("composite_structure_feature_order", [])
    geometric_weight = float(config.get("structure_geometric_feature_weight", 1.0))
    semantic_weight = float(config.get("structure_semantic_feature_weight", 2.5))
    return torch.tensor(
        [
            geometric_weight if field_name in COMPOSITE_STRUCTURE_GEOMETRIC_FEATURES else semantic_weight
            for field_name in feature_order
        ],
        dtype=torch.float32,
    )


def _run_epoch(
    model,
    dataloader,
    optimizer,
    sequence_criterion,
    recipe_criterion,
    param_loss_weight: float,
    recipe_loss_weight: float,
    structure_loss_weight: float,
    param_feature_weights: torch.Tensor,
    structure_feature_weights: torch.Tensor,
    train: bool,
) -> dict:
    device = next(model.parameters()).device
    model.train(mode=train)
    total_loss = 0.0
    total_sequence_loss = 0.0
    total_param_loss = 0.0
    total_recipe_loss = 0.0
    total_structure_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    exact_sequences = 0
    total_param_abs_error = 0.0
    total_param_entries = 0.0
    total_recipes = 0
    correct_recipes = 0
    total_structure_abs_error = 0.0
    total_structure_entries = 0.0

    for token_ids, lexical_features, op_targets, param_targets, param_masks, structure_targets, structure_masks, recipe_targets in dataloader:
        token_ids = token_ids.to(device)
        lexical_features = lexical_features.to(device)
        op_targets = op_targets.to(device)
        param_targets = param_targets.to(device)
        param_masks = param_masks.to(device)
        structure_targets = structure_targets.to(device)
        structure_masks = structure_masks.to(device)
        recipe_targets = recipe_targets.to(device)
        with torch.set_grad_enabled(train):
            sequence_logits, param_predictions, recipe_logits, structure_predictions = model(
                token_ids,
                lexical_features=lexical_features,
                recipe_indices=recipe_targets if train else None,
            )
            sequence_loss = sequence_criterion(sequence_logits.view(-1, sequence_logits.shape[-1]), op_targets.view(-1))
            recipe_loss = recipe_criterion(recipe_logits, recipe_targets) if recipe_logits is not None else torch.tensor(0.0, device=device)
            param_predictions_flat = param_predictions.view(param_predictions.shape[0], -1)
            param_loss_unreduced = F.smooth_l1_loss(param_predictions_flat, param_targets, reduction="none")
            weighted_param_mask = param_masks * param_feature_weights.to(device)
            param_loss = (param_loss_unreduced * weighted_param_mask).sum() / weighted_param_mask.sum().clamp_min(1.0)
            if structure_predictions is not None:
                structure_loss_unreduced = F.smooth_l1_loss(structure_predictions, structure_targets, reduction="none")
                weighted_structure_mask = structure_masks * structure_feature_weights.to(device)
                structure_loss = (structure_loss_unreduced * weighted_structure_mask).sum() / weighted_structure_mask.sum().clamp_min(1.0)
            else:
                structure_loss = torch.tensor(0.0, device=device)
            loss = (
                sequence_loss
                + (param_loss_weight * param_loss)
                + (recipe_loss_weight * recipe_loss)
                + (structure_loss_weight * structure_loss)
            )
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        predictions = sequence_logits.argmax(dim=-1)
        recipe_predictions = recipe_logits.argmax(dim=1) if recipe_logits is not None else recipe_targets
        total_loss += float(loss.detach().cpu().item()) * token_ids.shape[0]
        total_sequence_loss += float(sequence_loss.detach().cpu().item()) * token_ids.shape[0]
        total_param_loss += float(param_loss.detach().cpu().item()) * token_ids.shape[0]
        total_recipe_loss += float(recipe_loss.detach().cpu().item()) * token_ids.shape[0]
        total_structure_loss += float(structure_loss.detach().cpu().item()) * token_ids.shape[0]
        total_tokens += int(op_targets.numel())
        correct_tokens += int((predictions == op_targets).sum().item())
        exact_sequences += int(torch.all(predictions == op_targets, dim=1).sum().item())
        total_param_abs_error += float((param_predictions_flat - param_targets).abs().mul(param_masks).sum().item())
        total_param_entries += float(param_masks.sum().item())
        if structure_predictions is not None:
            weighted_structure_mask = structure_masks * structure_feature_weights.to(device)
            total_structure_abs_error += float((structure_predictions - structure_targets).abs().mul(weighted_structure_mask).sum().item())
            total_structure_entries += float(weighted_structure_mask.sum().item())
        total_recipes += int(recipe_targets.numel())
        correct_recipes += int((recipe_predictions == recipe_targets).sum().item())

    sample_count = max(len(dataloader.dataset), 1)
    return {
        "loss": total_loss / sample_count,
        "sequence_loss": total_sequence_loss / sample_count,
        "param_loss": total_param_loss / sample_count,
        "recipe_loss": total_recipe_loss / sample_count,
        "structure_loss": total_structure_loss / sample_count,
        "token_accuracy": correct_tokens / max(total_tokens, 1),
        "exact_sequence_accuracy": exact_sequences / sample_count,
        "param_mae": total_param_abs_error / max(total_param_entries, 1.0),
        "structure_mae": total_structure_abs_error / max(total_structure_entries, 1.0),
        "recipe_accuracy": correct_recipes / max(total_recipes, 1),
    }


def train_composite_model(config_path: str | Path) -> dict:
    config = load_yaml_config(config_path)
    logger = configure_logging("outputs/logs/train_composite.log")
    set_global_seed(int(config.get("seed", 42)))

    artifact = torch.load(config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"), map_location="cpu")
    train_loader = _create_dataloader(artifact["train"], batch_size=int(config.get("batch_size", 16)), shuffle=True)
    val_loader = _create_dataloader(artifact["val"], batch_size=int(config.get("batch_size", 16)), shuffle=False)
    enable_recipe_conditioning = bool(config.get("enable_recipe_conditioning", False))
    recipe_vocab_size = len(artifact.get("recipe_vocab", {})) if enable_recipe_conditioning else 0
    recipe_embedding_dim = int(config.get("recipe_embedding_dim", 8))
    structure_dim = len(artifact.get("composite_structure_feature_order", []))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompositeSequenceNet(
        vocab_size=len(artifact["text_vocab"]["token_to_id"]),
        op_vocab_size=len(artifact["op_vocab"]),
        max_ops=int(artifact["max_ops"]),
        param_dim=len(artifact["composite_param_feature_order"]),
        embedding_dim=int(config.get("embedding_dim", 64)),
        hidden_size=int(config.get("hidden_size", 128)),
        lexical_feature_dim=int(artifact.get("lexical_feature_dim", 0)),
        recipe_vocab_size=recipe_vocab_size,
        recipe_embedding_dim=recipe_embedding_dim,
        structure_dim=structure_dim,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    sequence_criterion = nn.CrossEntropyLoss()
    recipe_criterion = nn.CrossEntropyLoss()
    param_loss_weight = float(config.get("param_loss_weight", 1.0))
    recipe_loss_weight = float(config.get("recipe_loss_weight", 0.1)) if enable_recipe_conditioning else 0.0
    structure_loss_weight = float(config.get("structure_loss_weight", 0.35)) if structure_dim > 0 else 0.0
    param_feature_weights = _build_param_feature_weights(artifact, config)
    structure_feature_weights = _build_structure_feature_weights(artifact, config) if structure_dim > 0 else torch.zeros(0, dtype=torch.float32)

    best_exact = -1.0
    best_val_loss = float("inf")
    best_checkpoint_payload: dict | None = None
    history: list[dict] = []
    checkpoint_path = Path(config.get("checkpoint_path", "outputs/models/composite_model.pt"))
    ensure_directory(checkpoint_path.parent)

    for epoch in range(1, int(config.get("epochs", 20)) + 1):
        train_metrics = _run_epoch(
            model,
            train_loader,
            optimizer,
            sequence_criterion,
            recipe_criterion,
            param_loss_weight,
            recipe_loss_weight,
            structure_loss_weight,
            param_feature_weights,
            structure_feature_weights,
            train=True,
        )
        val_metrics = _run_epoch(
            model,
            val_loader,
            optimizer,
            sequence_criterion,
            recipe_criterion,
            param_loss_weight,
            recipe_loss_weight,
            structure_loss_weight,
            param_feature_weights,
            structure_feature_weights,
            train=False,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        logger.info(
            "Epoch %s | train loss %.4f | val loss %.4f | val token acc %.4f | val exact %.4f | val recipe acc %.4f | val param mae %.4f | val structure mae %.4f",
            epoch,
            train_metrics["loss"],
            val_metrics["loss"],
            val_metrics["token_accuracy"],
            val_metrics["exact_sequence_accuracy"],
            val_metrics["recipe_accuracy"],
            val_metrics["param_mae"],
            val_metrics["structure_mae"],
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
            best_checkpoint_payload = _build_checkpoint_payload(
                model=model,
                artifact=artifact,
                config=config,
                recipe_vocab_size=recipe_vocab_size,
                recipe_embedding_dim=recipe_embedding_dim,
                structure_dim=structure_dim,
                best_exact=best_exact,
            )

    if best_checkpoint_payload is None:
        best_checkpoint_payload = _build_checkpoint_payload(
            model=model,
            artifact=artifact,
            config=config,
            recipe_vocab_size=recipe_vocab_size,
            recipe_embedding_dim=recipe_embedding_dim,
            structure_dim=structure_dim,
            best_exact=best_exact,
        )
    torch.save(best_checkpoint_payload, checkpoint_path)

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
