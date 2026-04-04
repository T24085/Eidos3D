"""Helpers for the interactive project dashboard."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectSnapshot:
    primitive_samples: int
    composite_samples: int
    primitive_val_accuracy: float | None
    primitive_val_mae: float | None
    composite_val_exact_accuracy: float | None
    composite_val_param_mae: float | None
    heldout_pass_rate: float | None
    heldout_structure_rate: float | None
    heldout_transform_mae: float | None
    inspection_grid_path: Path | None
    latest_composite_preview_path: Path | None


PRIMITIVE_EXAMPLE_PROMPTS = [
    "short wide cylinder",
    "tall narrow cylinder",
    "small sphere",
    "wide rectangular prism",
]

COMPOSITE_EXAMPLE_PROMPTS = [
    "base block with central pillar and round top",
    "two upright posts joined by a top beam",
    "bar across two balls",
    "three platform levels supporting a central cylinder and sphere",
]


def _safe_read_json(path: Path) -> object | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        row_count = sum(1 for _ in handle)
    return max(row_count - 1, 0)


def _latest_metric(metrics_path: Path, section: str, key: str) -> float | None:
    payload = _safe_read_json(metrics_path)
    if not isinstance(payload, list) or not payload:
        return None
    latest = payload[-1]
    if not isinstance(latest, dict):
        return None
    section_payload = latest.get(section)
    if not isinstance(section_payload, dict):
        return None
    value = section_payload.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _parse_leading_markdown_summary(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}

    parsed: dict[str, float] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("- ") or ":" not in line:
            if parsed:
                break
            continue
        label, raw_value = line[2:].split(":", maxsplit=1)
        value_text = raw_value.strip()
        try:
            parsed[label.strip().lower().replace(" ", "_").replace("-", "_")] = float(value_text)
        except ValueError:
            continue
    return parsed


def _latest_png(path: Path) -> Path | None:
    if not path.exists():
        return None
    images = sorted(path.glob("*.png"), key=lambda item: item.stat().st_mtime, reverse=True)
    return images[0] if images else None


def load_project_snapshot(root: Path | None = None) -> ProjectSnapshot:
    project_root = root or PROJECT_ROOT
    primitive_metrics = project_root / "outputs" / "eval" / "train_metrics.json"
    composite_metrics = project_root / "outputs" / "eval" / "composite_train_metrics.json"
    heldout_report = project_root / "outputs" / "eval" / "composite_heldout_prompt_report.md"
    layout_report = project_root / "outputs" / "eval" / "composite_layout_report.md"

    heldout_summary = _parse_leading_markdown_summary(heldout_report)
    layout_summary = _parse_leading_markdown_summary(layout_report)

    return ProjectSnapshot(
        primitive_samples=_count_csv_rows(project_root / "data" / "metadata" / "primitive_metadata.csv"),
        composite_samples=_count_csv_rows(project_root / "data" / "composite" / "metadata" / "composite_metadata.csv"),
        primitive_val_accuracy=_latest_metric(primitive_metrics, "val", "accuracy"),
        primitive_val_mae=_latest_metric(primitive_metrics, "val", "param_mae"),
        composite_val_exact_accuracy=_latest_metric(composite_metrics, "val", "exact_sequence_accuracy"),
        composite_val_param_mae=_latest_metric(composite_metrics, "val", "param_mae"),
        heldout_pass_rate=heldout_summary.get("pass_rate"),
        heldout_structure_rate=heldout_summary.get("structure_pass_rate"),
        heldout_transform_mae=layout_summary.get("transform_feature_mae"),
        inspection_grid_path=(project_root / "outputs" / "generated_stl" / "inspection_grid.png"),
        latest_composite_preview_path=_latest_png(project_root / "outputs" / "generated_composite_stl"),
    )


def format_percent(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value * 100:.1f}%"


def format_decimal(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"

