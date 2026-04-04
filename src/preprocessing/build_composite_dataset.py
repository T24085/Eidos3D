"""Build a training artifact for composite prompt-to-operation modeling."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_generation.composite_prompt_library import COMPOSITE_PROMPT_LIBRARY, classify_composite_prompt
from src.preprocessing.composite_param_codec import (
    COMPOSITE_PARAM_FEATURE_ORDER,
    build_composite_param_stats,
    encode_composite_operations,
)
from src.preprocessing.composite_structure_codec import (
    COMPOSITE_STRUCTURE_FEATURE_ORDER,
    build_composite_structure_stats,
    encode_composite_structure_targets,
)
from src.preprocessing.split_data import split_indices
from src.preprocessing.text_encoder import VocabularyEncoder
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


PAD_OP = "<pad>"


def _parse_operations(value: str | list[dict]) -> list[dict]:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def _alternate_train_prompts(recipe_name: str, prompt: str, *, limit: int) -> list[str]:
    if limit <= 0:
        return []
    candidates = [
        candidate
        for candidate in COMPOSITE_PROMPT_LIBRARY.get(recipe_name, {}).get("train", [])
        if candidate != prompt
    ]
    if not candidates:
        return []
    start = sum(ord(char) for char in prompt) % len(candidates)
    ordered = candidates[start:] + candidates[:start]
    return ordered[:limit]


def build_composite_dataset(
    metadata_csv_path: str | Path,
    output_path: str | Path,
    *,
    train_split: float = 0.8,
    seed: int = 42,
    max_prompt_length: int = 10,
    max_ops: int = 5,
    train_prompt_augmentation_limit: int = 2,
) -> dict:
    logger = configure_logging("outputs/logs/build_composite_dataset.log")
    set_global_seed(seed)
    frame = pd.read_csv(metadata_csv_path)

    prompts = frame["prompt"].astype(str).tolist()
    operations_per_sample = [_parse_operations(value) for value in frame["operations"].tolist()]
    recipe_names = frame["recipe_name"].astype(str).tolist()
    layout_variants = frame["layout_variant"].astype(str).tolist() if "layout_variant" in frame.columns else ["canonical"] * len(frame)
    if "prompt_split" in frame.columns:
        prompt_splits = [str(value) for value in frame["prompt_split"].tolist()]
    else:
        prompt_splits = [classify_composite_prompt(recipe_name, prompt) for recipe_name, prompt in zip(recipe_names, prompts, strict=True)]

    trainable_prompts = [prompt for prompt, prompt_split in zip(prompts, prompt_splits, strict=True) if prompt_split != "heldout"]
    augmented_train_prompts: list[str] = []
    for prompt, recipe_name, prompt_split in zip(prompts, recipe_names, prompt_splits, strict=True):
        if prompt_split == "heldout":
            continue
        augmented_train_prompts.extend(
            _alternate_train_prompts(
                recipe_name,
                prompt,
                limit=train_prompt_augmentation_limit,
            )
        )
    text_encoder = VocabularyEncoder().fit(trainable_prompts)
    if augmented_train_prompts:
        text_encoder.fit(augmented_train_prompts)
    token_ids = np.asarray(
        [text_encoder.encode(prompt, max_length=max_prompt_length) for prompt in prompts],
        dtype=np.int64,
    )
    lexical_features = np.asarray(
        [text_encoder.encode_lexical_features(prompt) for prompt in prompts],
        dtype=np.float32,
    )

    op_vocab = {PAD_OP: 0}
    for operations in operations_per_sample:
        for operation in operations[:max_ops]:
            op_name = operation["op"]
            if op_name not in op_vocab:
                op_vocab[op_name] = len(op_vocab)

    op_sequences: list[list[int]] = []
    for operations in operations_per_sample:
        encoded = [op_vocab[operation["op"]] for operation in operations[:max_ops]]
        encoded += [op_vocab[PAD_OP]] * max(0, max_ops - len(encoded))
        op_sequences.append(encoded[:max_ops])

    param_stats = build_composite_param_stats(operations_per_sample, max_ops=max_ops)
    normalized_param_vectors: list[list[float]] = []
    param_masks: list[list[int]] = []
    normalized_structure_vectors: list[list[float]] = []
    structure_masks: list[list[int]] = []
    for operations in operations_per_sample:
        normalized_vector, mask = encode_composite_operations(
            operations,
            max_ops=max_ops,
            stats=param_stats,
            normalize=True,
        )
        normalized_param_vectors.append(normalized_vector)
        param_masks.append(mask)
    structure_stats = build_composite_structure_stats(recipe_names, operations_per_sample)
    for recipe_name, operations in zip(recipe_names, operations_per_sample, strict=True):
        structure_vector, structure_mask = encode_composite_structure_targets(
            recipe_name,
            operations,
            stats=structure_stats,
            normalize=True,
        )
        normalized_structure_vectors.append(structure_vector)
        structure_masks.append(structure_mask)

    recipe_vocab = {name: index for index, name in enumerate(sorted(set(recipe_names)))}
    recipe_indices = np.asarray([recipe_vocab[name] for name in recipe_names], dtype=np.int64)

    trainable_indices = [index for index, prompt_split in enumerate(prompt_splits) if prompt_split != "heldout"]
    heldout_indices = [index for index, prompt_split in enumerate(prompt_splits) if prompt_split == "heldout"]
    train_indices, val_indices = split_indices(trainable_indices, train_fraction=train_split, seed=seed)

    augmented_train_token_ids: list[list[int]] = token_ids[train_indices].tolist()
    augmented_train_lexical_features: list[list[float]] = lexical_features[train_indices].tolist()
    augmented_train_op_sequences: list[list[int]] = np.asarray(op_sequences, dtype=np.int64)[train_indices].tolist()
    augmented_train_param_vectors: list[list[float]] = np.asarray(normalized_param_vectors, dtype=np.float32)[train_indices].tolist()
    augmented_train_param_masks: list[list[float]] = np.asarray(param_masks, dtype=np.float32)[train_indices].tolist()
    augmented_train_structure_vectors: list[list[float]] = np.asarray(normalized_structure_vectors, dtype=np.float32)[train_indices].tolist()
    augmented_train_structure_masks: list[list[float]] = np.asarray(structure_masks, dtype=np.float32)[train_indices].tolist()
    augmented_train_recipe_indices: list[int] = recipe_indices[train_indices].tolist()
    augmented_train_prompts_output: list[str] = [prompts[i] for i in train_indices]

    for index in train_indices:
        for alternate_prompt in _alternate_train_prompts(
            recipe_names[index],
            prompts[index],
            limit=train_prompt_augmentation_limit,
        ):
            augmented_train_token_ids.append(text_encoder.encode(alternate_prompt, max_length=max_prompt_length))
            augmented_train_lexical_features.append(text_encoder.encode_lexical_features(alternate_prompt))
            augmented_train_op_sequences.append(op_sequences[index])
            augmented_train_param_vectors.append(normalized_param_vectors[index])
            augmented_train_param_masks.append(param_masks[index])
            augmented_train_structure_vectors.append(normalized_structure_vectors[index])
            augmented_train_structure_masks.append(structure_masks[index])
            augmented_train_recipe_indices.append(int(recipe_indices[index]))
            augmented_train_prompts_output.append(alternate_prompt)

    artifact = {
        "train": {
            "token_ids": augmented_train_token_ids,
            "lexical_features": augmented_train_lexical_features,
            "op_sequences": augmented_train_op_sequences,
            "param_vectors": augmented_train_param_vectors,
            "param_masks": augmented_train_param_masks,
            "structure_vectors": augmented_train_structure_vectors,
            "structure_masks": augmented_train_structure_masks,
            "recipe_indices": augmented_train_recipe_indices,
            "prompts": augmented_train_prompts_output,
            "base_sample_count": len(train_indices),
        },
        "val": {
            "token_ids": token_ids[val_indices].tolist(),
            "lexical_features": lexical_features[val_indices].tolist(),
            "op_sequences": np.asarray(op_sequences, dtype=np.int64)[val_indices].tolist(),
            "param_vectors": np.asarray(normalized_param_vectors, dtype=np.float32)[val_indices].tolist(),
            "param_masks": np.asarray(param_masks, dtype=np.float32)[val_indices].tolist(),
            "structure_vectors": np.asarray(normalized_structure_vectors, dtype=np.float32)[val_indices].tolist(),
            "structure_masks": np.asarray(structure_masks, dtype=np.float32)[val_indices].tolist(),
            "recipe_indices": recipe_indices[val_indices].tolist(),
            "prompts": [prompts[i] for i in val_indices],
        },
        "heldout": {
            "token_ids": token_ids[heldout_indices].tolist(),
            "lexical_features": lexical_features[heldout_indices].tolist(),
            "op_sequences": np.asarray(op_sequences, dtype=np.int64)[heldout_indices].tolist(),
            "param_vectors": np.asarray(normalized_param_vectors, dtype=np.float32)[heldout_indices].tolist(),
            "param_masks": np.asarray(param_masks, dtype=np.float32)[heldout_indices].tolist(),
            "structure_vectors": np.asarray(normalized_structure_vectors, dtype=np.float32)[heldout_indices].tolist(),
            "structure_masks": np.asarray(structure_masks, dtype=np.float32)[heldout_indices].tolist(),
            "recipe_indices": recipe_indices[heldout_indices].tolist(),
            "prompts": [prompts[i] for i in heldout_indices],
        },
        "text_vocab": text_encoder.to_dict(),
        "lexical_feature_dim": len(text_encoder.encode_lexical_features("")),
        "op_vocab": op_vocab,
        "recipe_vocab": recipe_vocab,
        "composite_param_feature_order": COMPOSITE_PARAM_FEATURE_ORDER,
        "composite_param_stats": param_stats,
        "composite_structure_feature_order": COMPOSITE_STRUCTURE_FEATURE_ORDER,
        "composite_structure_stats": structure_stats,
        "max_prompt_length": max_prompt_length,
        "max_ops": max_ops,
        "train_prompt_augmentation_limit": train_prompt_augmentation_limit,
        "metadata_csv_path": Path(metadata_csv_path).as_posix(),
        "examples": [
            {
                "id": frame.iloc[index]["id"],
                "prompt": prompts[index],
                "recipe_name": recipe_names[index],
                "prompt_split": prompt_splits[index],
                "layout_variant": layout_variants[index],
                "operations": operations_per_sample[index],
                "op_sequence": op_sequences[index],
                "param_vector": normalized_param_vectors[index],
                "param_mask": param_masks[index],
                "structure_vector": normalized_structure_vectors[index],
                "structure_mask": structure_masks[index],
            }
            for index in trainable_indices
        ],
        "heldout_examples": [
            {
                "id": frame.iloc[index]["id"],
                "prompt": prompts[index],
                "recipe_name": recipe_names[index],
                "prompt_split": prompt_splits[index],
                "layout_variant": layout_variants[index],
                "operations": operations_per_sample[index],
                "op_sequence": op_sequences[index],
                "param_vector": normalized_param_vectors[index],
                "param_mask": param_masks[index],
                "structure_vector": normalized_structure_vectors[index],
                "structure_mask": structure_masks[index],
            }
            for index in heldout_indices
        ],
    }
    output_target = Path(output_path)
    ensure_directory(output_target.parent)
    torch.save(artifact, output_target)
    logger.info("Saved composite dataset artifact to %s", output_target)
    return artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build composite training artifact")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--metadata-csv", default=None)
    parser.add_argument("--output-path", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    build_composite_dataset(
        metadata_csv_path=args.metadata_csv or config.get("metadata_csv_path", "data/composite/metadata/composite_metadata.csv"),
        output_path=args.output_path or config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        train_split=float(config.get("train_split", 0.8)),
        seed=int(config.get("seed", 42)),
        max_ops=int(config.get("max_operations", 5)),
        train_prompt_augmentation_limit=int(config.get("train_prompt_augmentation_limit", 2)),
    )


if __name__ == "__main__":
    main()
