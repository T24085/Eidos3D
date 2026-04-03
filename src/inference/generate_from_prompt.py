"""CLI for prompt-based primitive generation."""

from __future__ import annotations

import argparse
import json

from src.inference.pipeline import run_prompt_inference
from src.utils.config_loader import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate STL from a text prompt")
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--render-preview", action="store_true")
    parser.add_argument("--no-render-preview", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    render_preview = bool(config.get("render_preview", True))
    if args.render_preview:
        render_preview = True
    if args.no_render_preview:
        render_preview = False

    prediction = run_prompt_inference(
        args.prompt,
        checkpoint_path=config.get("checkpoint_path", "outputs/models/primitive_model.pt"),
        dataset_artifact_path=config.get("dataset_artifact_path", "data/processed/primitive_dataset.pt"),
        output_dir=args.output_dir or config.get("output_dir", "outputs/generated_stl"),
        render_preview=render_preview,
    )
    print(json.dumps(prediction.model_dump(), indent=2))


if __name__ == "__main__":
    main()
