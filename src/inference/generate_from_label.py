"""CLI for deterministic geometry generation from an explicit shape label."""

from __future__ import annotations

import argparse
import json

from src.data_generation.preview_renderer import render_mesh_preview
from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import build_primitive_mesh, clamp_params
from src.geometry.stl_exporter import export_mesh_to_stl
from src.utils.file_utils import ensure_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate primitive STL directly from a shape label and params")
    parser.add_argument("--shape-type", required=True)
    parser.add_argument("--params-json", required=True)
    parser.add_argument("--output-dir", default="outputs/generated_stl")
    parser.add_argument("--render-preview", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = json.loads(args.params_json)
    clamped = clamp_params(args.shape_type, params)
    mesh = build_primitive_mesh(args.shape_type, clamped)
    validation = validate_mesh(mesh)
    output_dir = ensure_directory(args.output_dir)
    stl_path = export_mesh_to_stl(mesh, output_dir / f"{args.shape_type}.stl")
    preview_path = None
    if args.render_preview:
        preview_path = render_mesh_preview(mesh, output_dir / f"{args.shape_type}.png")
    print(
        json.dumps(
            {
                "shape_type": args.shape_type,
                "params": clamped,
                "valid_mesh": validation.valid,
                "stl_path": stl_path,
                "preview_path": preview_path,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
