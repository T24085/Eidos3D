from pathlib import Path

from src.ui.dashboard import (
    _count_csv_rows,
    _latest_metric,
    _parse_leading_markdown_summary,
    format_decimal,
    format_percent,
)


def test_count_csv_rows_excludes_header(tmp_path: Path) -> None:
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("id,name\n1,a\n2,b\n", encoding="utf-8")
    assert _count_csv_rows(csv_path) == 2


def test_latest_metric_reads_last_validation_value(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        '[{"val": {"accuracy": 0.9}}, {"val": {"accuracy": 0.97}}]',
        encoding="utf-8",
    )
    assert _latest_metric(metrics_path, "val", "accuracy") == 0.97


def test_parse_leading_markdown_summary_reads_only_initial_bullets(tmp_path: Path) -> None:
    report_path = tmp_path / "report.md"
    report_path.write_text(
        "# Report\n\n- Pass rate: 0.915\n- Structure pass rate: 0.945\n\n## Details\n- Ignore me: 10\n",
        encoding="utf-8",
    )
    assert _parse_leading_markdown_summary(report_path) == {
        "pass_rate": 0.915,
        "structure_pass_rate": 0.945,
    }


def test_format_helpers_handle_missing_values() -> None:
    assert format_percent(None) == "--"
    assert format_decimal(None) == "--"
