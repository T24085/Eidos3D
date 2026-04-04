"""Report dataset-level health metrics for composite generation."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.geometry.composite_builder import build_composite_mesh
from src.geometry.mesh_validator import validate_mesh
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def _parse_operations(value: str | list[dict]) -> list[dict]:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def evaluate_composite_dataset(metadata_csv_path: str | Path, output_json_path: str | Path) -> dict:
    logger = configure_logging("outputs/logs/evaluate_composite_dataset.log")
    frame = pd.read_csv(metadata_csv_path)
    recipe_counts = Counter(frame["recipe_name"].astype(str).tolist())
    layout_variant_counts = Counter(frame["layout_variant"].astype(str).tolist()) if "layout_variant" in frame.columns else Counter()
    op_counts: Counter[str] = Counter()
    valid_rebuilds = 0
    extents: list[float] = []

    for row in frame.to_dict(orient="records"):
        operations = _parse_operations(row["operations"])
        for operation in operations:
            op_counts[operation["op"]] += 1
        mesh = build_composite_mesh(operations)
        validation = validate_mesh(mesh, require_watertight=False, max_triangles=30000, max_extent=200.0)
        if validation.valid:
            valid_rebuilds += 1
        extents.append(float(max(mesh.bounding_box.extents)))

    report = {
        "sample_count": int(len(frame)),
        "recipe_counts": dict(recipe_counts),
        "layout_variant_counts": dict(layout_variant_counts),
        "operation_counts": dict(op_counts),
        "valid_rebuild_rate": valid_rebuilds / max(len(frame), 1),
        "max_extent": max(extents) if extents else 0.0,
        "min_extent": min(extents) if extents else 0.0,
        "mean_extent": sum(extents) / max(len(extents), 1),
    }
    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path = output_json.with_suffix(".md")
    markdown_path.write_text(
        "\n".join(
            [
                "# Composite Dataset Report",
                "",
                f"- Sample count: {report['sample_count']}",
                f"- Valid rebuild rate: {report['valid_rebuild_rate']:.3f}",
                f"- Max extent: {report['max_extent']:.3f}",
                f"- Min extent: {report['min_extent']:.3f}",
                f"- Mean extent: {report['mean_extent']:.3f}",
                "",
                "## Recipe Counts",
                *[f"- {name}: {count}" for name, count in sorted(report["recipe_counts"].items())],
                "",
                "## Layout Variant Counts",
                *[f"- {name}: {count}" for name, count in sorted(report["layout_variant_counts"].items())],
                "",
                "## Operation Counts",
                *[f"- {name}: {count}" for name, count in sorted(report["operation_counts"].items())],
            ]
        ),
        encoding="utf-8",
    )
    logger.info("Saved composite dataset report to %s", output_json)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate composite dataset quality")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--metadata-csv", default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    evaluate_composite_dataset(
        metadata_csv_path=args.metadata_csv or config.get("metadata_csv_path", "data/composite/metadata/composite_metadata.csv"),
        output_json_path=args.output_json or config.get("dataset_report_path", "outputs/eval/composite_dataset_report.json"),
    )


if __name__ == "__main__":
    main()
