"""Summarize held-out composite prompt failures by family and prompt."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory


def analyze_composite_failures(
    *,
    report_json_path: str | Path = "outputs/eval/composite_heldout_prompt_report.json",
    metadata_csv_path: str | Path = "data/composite/metadata/composite_metadata.csv",
    output_json_path: str | Path = "outputs/eval/composite_failure_summary.json",
) -> dict:
    report = json.loads(Path(report_json_path).read_text(encoding="utf-8"))
    frame = pd.read_csv(metadata_csv_path)
    heldout = (
        frame[frame["prompt_split"] == "heldout"][["prompt", "recipe_name", "layout_variant"]]
        .drop_duplicates(subset=["prompt", "recipe_name"])
    )
    cases = pd.DataFrame(report["cases"])
    failures = cases[~cases["passed"]].merge(
        heldout,
        left_on=["prompt", "expected_recipe"],
        right_on=["prompt", "recipe_name"],
        how="left",
    )

    summary = {
        "total_failures": int(len(failures)),
        "by_expected_recipe": dict(Counter(failures["expected_recipe"]).most_common()),
        "by_expected_to_predicted": {
            f"{expected} -> {predicted}": count
            for (expected, predicted), count in Counter(
                zip(failures["expected_recipe"], failures["predicted_recipe"], strict=True)
            ).most_common()
        },
        "by_layout_variant": dict(Counter(failures["layout_variant"]).most_common()),
        "by_structure_reason": dict(
            Counter(reason for reasons in failures["structure_reasons"] for reason in reasons).most_common()
        ),
        "top_failure_prompts": failures[["prompt", "expected_recipe", "predicted_recipe", "layout_variant"]]
        .value_counts()
        .head(25)
        .reset_index(name="count")
        .to_dict(orient="records"),
    }

    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    output_json.with_suffix(".md").write_text(
        "\n".join(
            [
                "# Composite Failure Summary",
                "",
                f"- Total failures: {summary['total_failures']}",
                "",
                "## Expected To Predicted",
                *[f"- {name}: {count}" for name, count in summary["by_expected_to_predicted"].items()],
                "",
                "## Layout Variants",
                *[f"- {name}: {count}" for name, count in summary["by_layout_variant"].items()],
                "",
                "## Top Prompts",
                *[
                    f"- {row['expected_recipe']} -> {row['predicted_recipe']} | {row['layout_variant']} | {row['prompt']}: {row['count']}"
                    for row in summary["top_failure_prompts"]
                ],
            ]
        ),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze held-out composite prompt failures")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--metadata-csv", default=None)
    parser.add_argument("--output-json", default="outputs/eval/composite_failure_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    analyze_composite_failures(
        report_json_path=args.report_json or config.get("heldout_prompt_report_path", "outputs/eval/composite_heldout_prompt_report.json"),
        metadata_csv_path=args.metadata_csv or config.get("metadata_csv_path", "data/composite/metadata/composite_metadata.csv"),
        output_json_path=args.output_json,
    )


if __name__ == "__main__":
    main()
