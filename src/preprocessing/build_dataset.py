"""Convert metadata into training-ready tensors."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.preprocessing.param_normalizer import ParamNormalizer
from src.preprocessing.split_data import split_indices
from src.preprocessing.text_encoder import VocabularyEncoder
from src.schemas.metadata_schema import PrimitiveSampleMetadata
from src.utils.config_loader import load_yaml_config
from src.utils.constants import SHAPE_TYPE_TO_INDEX, SHARED_PARAM_ORDER
from src.utils.file_utils import ensure_directory, write_json
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


def _load_metadata_frame(path: str | Path) -> pd.DataFrame:
    target = Path(path)
    if target.suffix == ".csv":
        return pd.read_csv(target)
    if target.suffix == ".jsonl":
        rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported metadata file type: {target.suffix}")


def _parse_json_field(value: str | list | dict) -> list | dict:
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def build_processed_dataset(
    metadata_path: str | Path,
    output_path: str | Path,
    *,
    train_split: float = 0.8,
    seed: int = 42,
    max_length: int = 8,
) -> dict:
    logger = configure_logging("outputs/logs/build_dataset.log")
    set_global_seed(seed)
    dataframe = _load_metadata_frame(metadata_path)
    records: list[PrimitiveSampleMetadata] = []

    for row in dataframe.to_dict(orient="records"):
        preview_path = row.get("preview_path")
        if pd.isna(preview_path):
            preview_path = None
        metadata = PrimitiveSampleMetadata(
            id=row["id"],
            shape_type=row["shape_type"],
            prompt=row["prompt"],
            prompt_variants=_parse_json_field(row.get("prompt_variants", "[]")),
            params=_parse_json_field(row["params"]),
            shared_param_vector=_parse_json_field(row["shared_param_vector"]),
            param_mask=_parse_json_field(row["param_mask"]),
            stl_path=row["stl_path"],
            preview_path=preview_path,
            valid_mesh=bool(row["valid_mesh"]),
        )
        records.append(metadata)

    prompts = [record.prompt for record in records]
    encoder = VocabularyEncoder().fit(prompts)
    token_ids = np.asarray([encoder.encode(prompt, max_length=max_length) for prompt in prompts], dtype=np.int64)
    lexical_features = np.asarray([encoder.encode_lexical_features(prompt) for prompt in prompts], dtype=np.float32)
    shape_indices = np.asarray([SHAPE_TYPE_TO_INDEX[record.shape_type] for record in records], dtype=np.int64)
    param_vectors = np.asarray([record.shared_param_vector for record in records], dtype=np.float32)
    param_masks = np.asarray([record.param_mask for record in records], dtype=np.float32)

    normalizer = ParamNormalizer().fit(param_vectors)
    normalized_param_vectors = normalizer.transform(param_vectors).astype(np.float32)
    normalization_artifact = normalizer.to_artifact(SHARED_PARAM_ORDER).model_dump()

    indices = list(range(len(records)))
    train_indices, val_indices = split_indices(indices, train_fraction=train_split, seed=seed)

    artifact = {
        "train": {
            "token_ids": token_ids[train_indices].tolist(),
            "lexical_features": lexical_features[train_indices].tolist(),
            "shape_indices": shape_indices[train_indices].tolist(),
            "param_vectors": normalized_param_vectors[train_indices].tolist(),
            "param_masks": param_masks[train_indices].tolist(),
            "prompts": [prompts[i] for i in train_indices],
            "shape_types": [records[i].shape_type for i in train_indices],
        },
        "val": {
            "token_ids": token_ids[val_indices].tolist(),
            "lexical_features": lexical_features[val_indices].tolist(),
            "shape_indices": shape_indices[val_indices].tolist(),
            "param_vectors": normalized_param_vectors[val_indices].tolist(),
            "param_masks": param_masks[val_indices].tolist(),
            "prompts": [prompts[i] for i in val_indices],
            "shape_types": [records[i].shape_type for i in val_indices],
        },
        "vocab": encoder.to_dict(),
        "lexical_feature_dim": lexical_features.shape[1],
        "max_length": max_length,
        "normalization": normalization_artifact,
        "shape_types": [record.shape_type for record in records],
        "param_order": SHARED_PARAM_ORDER,
        "metadata_path": Path(metadata_path).as_posix(),
    }

    output_target = Path(output_path)
    ensure_directory(output_target.parent)
    torch.save(artifact, output_target)
    write_json(output_target.with_name("normalization_stats.json"), normalization_artifact)
    logger.info("Saved processed dataset artifact to %s", output_target)
    return artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build processed primitive dataset artifact")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--metadata-path", default="data/metadata/primitive_metadata.csv")
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--max-length", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    output_path = args.output_path or config.get("processed_dataset_path", "data/processed/primitive_dataset.pt")
    build_processed_dataset(
        metadata_path=args.metadata_path,
        output_path=output_path,
        train_split=float(config.get("train_split", 0.8)),
        seed=int(config.get("seed", 42)),
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
