"""Evaluate learned composite parameter and layout fidelity against stored examples."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.inference.composite_pipeline import load_composite_inference_bundle, predict_composite_prompt_result
from src.preprocessing.composite_param_codec import COMPOSITE_PARAM_FEATURE_ORDER, active_fields_for_op
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def _read_feature(operation: dict, field_name: str) -> float:
    if field_name in {"x", "y", "z"}:
        return float(operation.get("transform", {}).get(field_name, 0.0))
    if field_name in {"sx", "sy", "sz"}:
        return float(operation.get("params", {}).get(field_name, 1.0))
    return float(operation.get("params", {}).get(field_name, 0.0))


def _compare_case(example: dict, predicted_operations: list[dict]) -> dict:
    expected_operations = example["operations"]
    if len(expected_operations) != len(predicted_operations):
        return {
            "prompt": example["prompt"],
            "recipe_name": example["recipe_name"],
            "sequence_match": False,
            "feature_errors": {},
        }

    expected_op_names = [operation["op"] for operation in expected_operations]
    predicted_op_names = [operation["op"] for operation in predicted_operations]
    if expected_op_names != predicted_op_names:
        return {
            "prompt": example["prompt"],
            "recipe_name": example["recipe_name"],
            "sequence_match": False,
            "feature_errors": {},
        }

    feature_errors: dict[str, list[float]] = defaultdict(list)
    for expected_operation, predicted_operation in zip(expected_operations, predicted_operations, strict=True):
        for field_name in active_fields_for_op(expected_operation["op"]):
            feature_errors[field_name].append(
                abs(_read_feature(expected_operation, field_name) - _read_feature(predicted_operation, field_name))
            )

    return {
        "prompt": example["prompt"],
        "recipe_name": example["recipe_name"],
        "sequence_match": True,
        "feature_errors": {
            field_name: round(sum(values) / max(len(values), 1), 4)
            for field_name, values in sorted(feature_errors.items())
        },
    }


def _summarize_cases(cases: list[dict]) -> dict:
    matched_cases = [case for case in cases if case["sequence_match"]]
    per_feature_values: dict[str, list[float]] = defaultdict(list)
    for case in matched_cases:
        for field_name, error in case["feature_errors"].items():
            per_feature_values[field_name].append(float(error))

    per_feature_mae = {
        field_name: round(sum(values) / max(len(values), 1), 4)
        for field_name, values in sorted(per_feature_values.items())
    }
    shape_features = [field for field in COMPOSITE_PARAM_FEATURE_ORDER if field not in {"sx", "sy", "sz", "x", "y", "z"}]
    scale_features = ["sx", "sy", "sz"]
    transform_features = ["x", "y", "z"]

    def _group_mae(feature_names: list[str]) -> float:
        values = [per_feature_mae[field_name] for field_name in feature_names if field_name in per_feature_mae]
        return round(sum(values) / max(len(values), 1), 4) if values else 0.0

    return {
        "total_cases": len(cases),
        "sequence_matched_cases": len(matched_cases),
        "sequence_match_rate": round(len(matched_cases) / max(len(cases), 1), 4),
        "shape_feature_mae": _group_mae(shape_features),
        "scale_feature_mae": _group_mae(scale_features),
        "transform_feature_mae": _group_mae(transform_features),
        "per_feature_mae": per_feature_mae,
    }


def _build_markdown_report(report: dict) -> str:
    lines = [
        "# Composite Layout Evaluation",
        "",
        "## Canonical",
        "",
        f"- Cases: {report['canonical']['summary']['total_cases']}",
        f"- Sequence matched: {report['canonical']['summary']['sequence_matched_cases']}",
        f"- Sequence match rate: {report['canonical']['summary']['sequence_match_rate']:.3f}",
        f"- Shape feature MAE: {report['canonical']['summary']['shape_feature_mae']:.3f}",
        f"- Scale feature MAE: {report['canonical']['summary']['scale_feature_mae']:.3f}",
        f"- Transform feature MAE: {report['canonical']['summary']['transform_feature_mae']:.3f}",
        "",
        "## Held-out",
        "",
        f"- Cases: {report['heldout']['summary']['total_cases']}",
        f"- Sequence matched: {report['heldout']['summary']['sequence_matched_cases']}",
        f"- Sequence match rate: {report['heldout']['summary']['sequence_match_rate']:.3f}",
        f"- Shape feature MAE: {report['heldout']['summary']['shape_feature_mae']:.3f}",
        f"- Scale feature MAE: {report['heldout']['summary']['scale_feature_mae']:.3f}",
        f"- Transform feature MAE: {report['heldout']['summary']['transform_feature_mae']:.3f}",
        "",
    ]
    return "\n".join(lines)


def evaluate_composite_layouts(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_json_path: str | Path = "outputs/eval/composite_layout_report.json",
) -> dict:
    logger = configure_logging("outputs/logs/evaluate_composite_layouts.log")
    bundle = load_composite_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )

    canonical_cases = [
        _compare_case(example, predict_composite_prompt_result(bundle, example["prompt"]).operations)
        for example in bundle.examples
    ]
    heldout_cases = [
        _compare_case(example, predict_composite_prompt_result(bundle, example["prompt"]).operations)
        for example in bundle.heldout_examples
    ]

    report = {
        "canonical": {
            "summary": _summarize_cases(canonical_cases),
            "cases": canonical_cases,
        },
        "heldout": {
            "summary": _summarize_cases(heldout_cases),
            "cases": heldout_cases,
        },
    }

    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_json.with_suffix(".md").write_text(_build_markdown_report(report), encoding="utf-8")
    logger.info("Saved composite layout report to %s", output_json)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate composite layout fidelity")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--output-json", default="outputs/eval/composite_layout_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    evaluate_composite_layouts(
        checkpoint_path=config.get("checkpoint_path", "outputs/models/composite_model.pt"),
        dataset_artifact_path=config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        output_json_path=args.output_json,
    )


if __name__ == "__main__":
    main()
