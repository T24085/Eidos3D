"""Evaluate composite prompt inference on held-out paraphrased prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_generation.composite_prompt_library import heldout_prompt_cases
from src.geometry.composite_builder import build_composite_components
from src.inference.composite_pipeline import load_composite_inference_bundle, predict_composite_prompt_result
from src.training.evaluate_composite_prompts import STRUCTURE_CHECKS, _component_summary, _sequence_signature_matches
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def _recipe_prototypes(examples: list[dict]) -> dict[str, dict]:
    prototypes: dict[str, dict] = {}
    for example in examples:
        prototypes.setdefault(example["recipe_name"], example)
    return prototypes


def _evaluate_case(bundle, case: dict, prototypes: dict[str, dict]) -> dict:
    result = predict_composite_prompt_result(bundle, case["prompt"])
    prediction = result.prediction
    expected_recipe = case["expected_recipe"]
    expected_ops = [operation["op"] for operation in prototypes[expected_recipe]["operations"]]
    selected_ops = [operation["op"] for operation in result.operations]
    sequence_signature_match = _sequence_signature_matches(expected_recipe, expected_ops, selected_ops)
    components = build_composite_components(result.operations)
    summaries = [_component_summary(component) for component in components]
    structure_ok, structure_reasons = STRUCTURE_CHECKS[expected_recipe](summaries)
    return {
        "prompt": case["prompt"],
        "expected_recipe": expected_recipe,
        "predicted_recipe": prediction.template_recipe_name,
        "recipe_match": prediction.template_recipe_name == expected_recipe,
        "expected_ops": expected_ops,
        "selected_ops": selected_ops,
        "sequence_signature_match": sequence_signature_match,
        "structure_passed": structure_ok,
        "structure_reasons": structure_reasons,
        "selected_template_id": prediction.template_sample_id,
        "selected_template_prompt": prediction.template_prompt,
        "reconstruction_mode": prediction.reconstruction_mode,
        "used_template_fallback": prediction.used_template_fallback,
        "valid_mesh": prediction.valid_mesh,
        "passed": (
            prediction.valid_mesh
            and prediction.template_recipe_name == expected_recipe
            and sequence_signature_match
            and structure_ok
        ),
    }


def _build_markdown_report(report: dict) -> str:
    lines = [
        "# Composite Held-Out Prompt Evaluation",
        "",
        f"- Cases: {report['summary']['total_cases']}",
        f"- Passed: {report['summary']['passed_cases']}",
        f"- Pass rate: {report['summary']['pass_rate']:.3f}",
        f"- Recipe match rate: {report['summary']['recipe_match_rate']:.3f}",
        f"- Sequence signature rate: {report['summary']['sequence_signature_rate']:.3f}",
        f"- Structure pass rate: {report['summary']['structure_pass_rate']:.3f}",
        "",
    ]
    for case in report["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        lines.append(f"## {case['prompt']} - {status}")
        lines.append("")
        lines.append(f"- Expected recipe: `{case['expected_recipe']}`")
        lines.append(f"- Predicted recipe: `{case['predicted_recipe']}`")
        lines.append(f"- Selected template prompt: `{case['selected_template_prompt']}`")
        lines.append(f"- Recipe match: `{case['recipe_match']}`")
        lines.append(f"- Sequence signature match: `{case['sequence_signature_match']}`")
        lines.append(f"- Structure passed: `{case['structure_passed']}`")
        if case["structure_reasons"]:
            lines.append(f"- Structure notes: `{'; '.join(case['structure_reasons'])}`")
        lines.append("")
    return "\n".join(lines)


def evaluate_composite_heldout_prompts(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_json_path: str | Path = "outputs/eval/composite_heldout_prompt_report.json",
) -> dict:
    logger = configure_logging("outputs/logs/evaluate_composite_heldout_prompts.log")
    bundle = load_composite_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )
    prototypes = _recipe_prototypes(bundle.examples)
    actual_cases = (
        [{"prompt": example["prompt"], "expected_recipe": example["recipe_name"]} for example in bundle.heldout_examples]
        if bundle.heldout_examples
        else heldout_prompt_cases()
    )
    cases = [_evaluate_case(bundle, case, prototypes) for case in actual_cases if case["expected_recipe"] in prototypes]
    total_cases = len(cases)
    passed_cases = sum(1 for case in cases if case["passed"])
    recipe_matches = sum(1 for case in cases if case["recipe_match"])
    signature_matches = sum(1 for case in cases if case["sequence_signature_match"])
    structure_matches = sum(1 for case in cases if case["structure_passed"])
    report = {
        "summary": {
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "pass_rate": passed_cases / max(total_cases, 1),
            "recipe_match_rate": recipe_matches / max(total_cases, 1),
            "sequence_signature_rate": signature_matches / max(total_cases, 1),
            "structure_pass_rate": structure_matches / max(total_cases, 1),
        },
        "cases": cases,
    }
    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_json.with_suffix(".md").write_text(_build_markdown_report(report), encoding="utf-8")
    logger.info("Saved composite held-out prompt report to %s", output_json)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate held-out composite prompts")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--output-json", default="outputs/eval/composite_heldout_prompt_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    evaluate_composite_heldout_prompts(
        checkpoint_path=config.get("checkpoint_path", "outputs/models/composite_model.pt"),
        dataset_artifact_path=config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        output_json_path=args.output_json,
    )


if __name__ == "__main__":
    main()
