"""CLI for composite prompt-to-STL generation."""

from __future__ import annotations

import argparse
import json

from src.inference.composite_pipeline import run_composite_prompt_inference
from src.utils.config_loader import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate composite STL from a prompt")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", default="outputs/generated_composite_stl")
    parser.add_argument("--render-preview", action="store_true")
    parser.add_argument("--no-render-preview", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    render_preview = False
    if args.render_preview:
        render_preview = True
    if args.no_render_preview:
        render_preview = False

    prediction = run_composite_prompt_inference(
        args.prompt,
        checkpoint_path=config.get("checkpoint_path", "outputs/models/composite_model.pt"),
        dataset_artifact_path=config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        output_dir=args.output_dir,
        render_preview=render_preview,
    )
    print(json.dumps(prediction.model_dump(), indent=2))


if __name__ == "__main__":
    main()
