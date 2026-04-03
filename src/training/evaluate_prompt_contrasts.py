"""Evaluate contrastive prompt pairs against expected directional behavior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from src.inference.pipeline import load_inference_bundle, predict_prompt
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def _cylinder_ratio(prediction: dict) -> float:
    radius = prediction["decoded_params"]["radius"]
    height = prediction["decoded_params"]["height"]
    return height / max(radius, 1e-6)


def _torus_thickness(prediction: dict) -> float:
    params = prediction["decoded_params"]
    return params["outer_radius"] - params["inner_radius"]


def _footprint(prediction: dict) -> float:
    params = prediction["decoded_params"]
    width = params.get("width", 0.0)
    depth = params.get("depth", width)
    return (width + depth) / 2.0


def _compare_greater(left: float, right: float, margin: float = 0.0) -> bool:
    return left > right + margin


def _compare_less(left: float, right: float, margin: float = 0.0) -> bool:
    return left + margin < right


def _evaluate_case(case: dict, predictions: dict[str, dict]) -> dict:
    first = predictions[case["first_prompt"]]
    second = predictions[case["second_prompt"]]
    checks: list[dict] = []
    for check in case["checks"]:
        extractor: Callable[[dict], float] = check["extractor"]
        comparator: Callable[[float, float, float], bool] = check["comparator"]
        first_value = extractor(first)
        second_value = extractor(second)
        passed = comparator(first_value, second_value, check.get("margin", 0.0))
        checks.append(
            {
                "label": check["label"],
                "first_value": round(float(first_value), 4),
                "second_value": round(float(second_value), 4),
                "passed": passed,
            }
        )

    shape_match = first["shape_type"] == case["expected_shape"] and second["shape_type"] == case["expected_shape"]
    passed = shape_match and all(check["passed"] for check in checks)
    return {
        "name": case["name"],
        "expected_shape": case["expected_shape"],
        "first_prompt": case["first_prompt"],
        "second_prompt": case["second_prompt"],
        "first_prediction": first,
        "second_prediction": second,
        "shape_match": shape_match,
        "checks": checks,
        "passed": passed,
    }


def default_contrast_cases() -> list[dict]:
    return [
        {
            "name": "Cylinder Height Contrast",
            "expected_shape": "cylinder",
            "first_prompt": "short cylinder",
            "second_prompt": "tall cylinder",
            "checks": [
                {"label": "height increases", "extractor": lambda p: p["decoded_params"]["height"], "comparator": _compare_less, "margin": 2.0},
                {"label": "aspect ratio increases", "extractor": _cylinder_ratio, "comparator": _compare_less, "margin": 0.2},
            ],
        },
        {
            "name": "Cylinder Width Contrast",
            "expected_shape": "cylinder",
            "first_prompt": "wide cylinder",
            "second_prompt": "narrow cylinder",
            "checks": [
                {"label": "radius decreases", "extractor": lambda p: p["decoded_params"]["radius"], "comparator": _compare_greater, "margin": 1.0},
            ],
        },
        {
            "name": "Cylinder Combined Contrast",
            "expected_shape": "cylinder",
            "first_prompt": "short wide cylinder",
            "second_prompt": "tall narrow cylinder",
            "checks": [
                {"label": "radius contrast", "extractor": lambda p: p["decoded_params"]["radius"], "comparator": _compare_greater, "margin": 1.0},
                {"label": "height contrast", "extractor": lambda p: p["decoded_params"]["height"], "comparator": _compare_less, "margin": 2.0},
            ],
        },
        {
            "name": "Sphere Size Contrast",
            "expected_shape": "sphere",
            "first_prompt": "small sphere",
            "second_prompt": "large sphere",
            "checks": [
                {"label": "radius increases", "extractor": lambda p: p["decoded_params"]["radius"], "comparator": _compare_less, "margin": 1.0},
            ],
        },
        {
            "name": "Torus Thickness Contrast",
            "expected_shape": "torus",
            "first_prompt": "thin torus",
            "second_prompt": "thick torus",
            "checks": [
                {"label": "ring thickness increases", "extractor": _torus_thickness, "comparator": _compare_less, "margin": 1.0},
            ],
        },
        {
            "name": "Rectangular Prism Width Contrast",
            "expected_shape": "rectangular_prism",
            "first_prompt": "wide rectangular prism",
            "second_prompt": "narrow rectangular prism",
            "checks": [
                {"label": "footprint decreases", "extractor": _footprint, "comparator": _compare_greater, "margin": 2.0},
            ],
        },
        {
            "name": "Pyramid Combined Contrast",
            "expected_shape": "pyramid",
            "first_prompt": "short wide pyramid",
            "second_prompt": "tall narrow pyramid",
            "checks": [
                {"label": "footprint contrast", "extractor": _footprint, "comparator": _compare_greater, "margin": 2.0},
                {"label": "height contrast", "extractor": lambda p: p["decoded_params"]["height"], "comparator": _compare_less, "margin": 2.0},
            ],
        },
    ]


def build_markdown_report(results: dict) -> str:
    lines = [
        "# Prompt Contrast Evaluation",
        "",
        f"- Cases: {results['summary']['total_cases']}",
        f"- Passed: {results['summary']['passed_cases']}",
        f"- Pass rate: {results['summary']['pass_rate']:.3f}",
        "",
    ]
    for case in results["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        lines.append(f"## {case['name']} - {status}")
        lines.append("")
        lines.append(f"- Expected shape: `{case['expected_shape']}`")
        lines.append(f"- First prompt: `{case['first_prompt']}` -> `{case['first_prediction']['shape_type']}` {case['first_prediction']['decoded_params']}")
        lines.append(f"- Second prompt: `{case['second_prompt']}` -> `{case['second_prediction']['shape_type']}` {case['second_prediction']['decoded_params']}")
        lines.append(f"- Shape match: `{case['shape_match']}`")
        for check in case["checks"]:
            lines.append(
                f"- {check['label']}: `{check['first_value']}` vs `{check['second_value']}` -> `{check['passed']}`"
            )
        lines.append("")
    return "\n".join(lines)


def evaluate_prompt_contrasts(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_json_path: str | Path = "outputs/eval/prompt_contrasts.json",
) -> dict:
    logger = configure_logging("outputs/logs/evaluate_prompt_contrasts.log")
    bundle = load_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )

    prompts = {
        prompt
        for case in default_contrast_cases()
        for prompt in (case["first_prompt"], case["second_prompt"])
    }
    predictions = {
        prompt: predict_prompt(bundle, prompt).model_dump()
        for prompt in sorted(prompts)
    }

    case_results = [_evaluate_case(case, predictions) for case in default_contrast_cases()]
    passed_cases = sum(1 for case in case_results if case["passed"])
    results = {
        "summary": {
            "total_cases": len(case_results),
            "passed_cases": passed_cases,
            "pass_rate": passed_cases / max(len(case_results), 1),
        },
        "cases": case_results,
    }

    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    markdown_path = output_json.with_suffix(".md")
    markdown_path.write_text(build_markdown_report(results), encoding="utf-8")
    logger.info("Saved prompt contrast results to %s", output_json)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate contrastive prompt behavior")
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--output-json", default="outputs/eval/prompt_contrasts.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    evaluate_prompt_contrasts(
        checkpoint_path=config.get("checkpoint_path", "outputs/models/primitive_model.pt"),
        dataset_artifact_path=config.get("dataset_artifact_path", "data/processed/primitive_dataset.pt"),
        output_json_path=args.output_json,
    )


if __name__ == "__main__":
    main()
