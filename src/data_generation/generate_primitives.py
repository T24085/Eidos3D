"""CLI for generating primitive STL datasets."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

from src.data_generation.preview_renderer import render_mesh_preview
from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import build_primitive_mesh
from src.geometry.stl_exporter import export_mesh_to_stl
from src.schemas.metadata_schema import PrimitiveSampleMetadata
from src.utils.config_loader import load_yaml_config
from src.utils.constants import DEFAULT_PARAM_RANGES, SHAPE_PARAM_MAP, SHAPE_TYPES, SHARED_PARAM_ORDER, build_param_mask
from src.utils.file_utils import append_jsonl, ensure_directory, write_json
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


ID_PATTERN = re.compile(r"primitive_(\d{6})\.json$")


def weighted_choice(probabilities: dict[str, float]) -> str:
    return random.choices(list(probabilities.keys()), weights=list(probabilities.values()), k=1)[0]


def triangular_sample(low: float, high: float) -> float:
    midpoint = (low + high) / 2.0
    return round(random.triangular(low, high, midpoint), 3)


def adjective_focus_sample(low: float, high: float) -> float:
    span = high - low
    lower_band = (low, low + span * 0.3)
    upper_band = (high - span * 0.3, high)
    band = lower_band if random.random() < 0.5 else upper_band
    return round(random.uniform(*band), 3)


def sample_value(low: float, high: float, sampling_profile: str) -> float:
    if sampling_profile == "adjective_focus":
        return adjective_focus_sample(low, high)
    return triangular_sample(low, high)


def sample_shape_params(
    shape_type: str,
    param_ranges: dict[str, tuple[float, float]],
    *,
    sampling_profile: str = "balanced",
) -> dict[str, float]:
    params = {
        name: sample_value(*param_ranges[name], sampling_profile=sampling_profile)
        for name in SHAPE_PARAM_MAP[shape_type]
    }
    if shape_type == "torus" and params["inner_radius"] >= params["outer_radius"]:
        params["inner_radius"] = round(max(param_ranges["inner_radius"][0], params["outer_radius"] * 0.6), 3)
    return params


def build_shared_param_vector(params: dict[str, float]) -> list[float]:
    return [float(params.get(name, 0.0)) for name in SHARED_PARAM_ORDER]


def _ratio_descriptor(value: float, low: float, high: float, *, lower: str, upper: str) -> str | None:
    ratio = (value - low) / max(high - low, 1e-6)
    if ratio <= 0.33:
        return lower
    if ratio >= 0.67:
        return upper
    return None


def _size_descriptor(value: float, bounds: tuple[float, float]) -> str | None:
    return _ratio_descriptor(value, *bounds, lower="small", upper="large")


def _unique_variants(candidates: list[str]) -> list[str]:
    seen: set[str] = set()
    variants: list[str] = []
    for candidate in candidates:
        normalized = " ".join(candidate.strip().split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            variants.append(normalized)
    return variants[:3]


def generate_prompt_variants(shape_type: str, params: dict[str, float], param_ranges: dict[str, tuple[float, float]]) -> list[str]:
    base_names = {
        "cube": ["cube"],
        "rectangular_prism": ["rectangular prism", "rectangular block", "box"],
        "cylinder": ["cylinder"],
        "cone": ["cone"],
        "sphere": ["sphere", "ball"],
        "torus": ["torus", "ring"],
        "pyramid": ["pyramid"],
        "wedge": ["wedge", "ramp"],
    }
    base_name = random.choice(base_names[shape_type])
    candidates = [base_name]

    if shape_type in {"cylinder", "cone"}:
        height_desc = None
        width_desc = _ratio_descriptor(params["radius"], *param_ranges["radius"], lower="narrow", upper="wide")
        aspect = params["height"] / max(params["radius"] * 2.0, 1e-6)
        if aspect >= 1.6:
            height_desc = "tall"
        elif aspect <= 0.8:
            height_desc = "short"
        size_desc = _size_descriptor((params["height"] + params["radius"] * 2.0) / 2.0, param_ranges["height"])

        if height_desc and width_desc:
            candidates.append(f"{height_desc} {width_desc} {base_name}")
        if height_desc:
            candidates.append(f"{height_desc} {base_name}")
        if width_desc:
            candidates.append(f"{width_desc} {base_name}")
        if size_desc:
            candidates.append(f"{size_desc} {base_name}")

    elif shape_type == "cube":
        size_desc = _size_descriptor(params["width"], param_ranges["width"])
        if size_desc:
            candidates.extend([f"{size_desc} {base_name}", base_name])

    elif shape_type == "sphere":
        size_desc = _size_descriptor(params["radius"], param_ranges["radius"])
        if size_desc:
            candidates.extend([f"{size_desc} {base_name}", f"{size_desc} sphere"])

    elif shape_type == "torus":
        size_desc = _size_descriptor(params["outer_radius"], param_ranges["outer_radius"])
        thickness_ratio = (params["outer_radius"] - params["inner_radius"]) / max(params["outer_radius"], 1e-6)
        thickness_desc = "thick" if thickness_ratio >= 0.45 else "thin"
        if size_desc:
            candidates.append(f"{size_desc} {base_name}")
        candidates.append(f"{thickness_desc} {base_name}")

    else:
        width_value = max(params.get("width", 0.0), params.get("depth", 0.0))
        width_desc = _ratio_descriptor(width_value, *param_ranges["width"], lower="narrow", upper="wide")
        height_desc = None
        if "height" in params:
            footprint = max(width_value, 1e-6)
            aspect = params["height"] / footprint
            if aspect >= 1.25:
                height_desc = "tall"
            elif aspect <= 0.75:
                height_desc = "short"
        size_desc = _size_descriptor(
            sum(float(params[name]) for name in params) / max(len(params), 1),
            param_ranges["height"],
        )
        if height_desc and width_desc:
            candidates.append(f"{height_desc} {width_desc} {base_name}")
        if width_desc:
            candidates.append(f"{width_desc} {base_name}")
        if height_desc:
            candidates.append(f"{height_desc} {base_name}")
        if size_desc:
            candidates.append(f"{size_desc} {base_name}")

    return _unique_variants(candidates)


def choose_prompt(prompt_variants: list[str], descriptive_bias: float, force_descriptive: bool = False) -> str:
    descriptive = [variant for variant in prompt_variants if " " in variant]
    generic = [variant for variant in prompt_variants if " " not in variant]
    if force_descriptive and descriptive:
        return random.choice(descriptive)
    if descriptive and (not generic or random.random() < descriptive_bias):
        return random.choice(descriptive)
    return random.choice(generic or prompt_variants)


def build_metadata_row(
    sample_id: str,
    shape_type: str,
    prompt: str,
    prompt_variants: list[str],
    params: dict[str, float],
    stl_path: str,
    preview_path: str | None,
    valid_mesh: bool,
) -> PrimitiveSampleMetadata:
    return PrimitiveSampleMetadata(
        id=sample_id,
        shape_type=shape_type,
        prompt=prompt,
        prompt_variants=prompt_variants,
        params=params,
        shared_param_vector=build_shared_param_vector(params),
        param_mask=build_param_mask(shape_type),
        stl_path=stl_path,
        preview_path=preview_path,
        valid_mesh=valid_mesh,
    )


def _next_sample_index(metadata_dir: Path) -> int:
    max_index = 0
    for path in metadata_dir.glob("primitive_*.json"):
        match = ID_PATTERN.match(path.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return max_index + 1


def generate_dataset(
    count: int,
    config: dict,
    *,
    output_dir: str | None = None,
    seed: int | None = None,
    render_previews: bool | None = None,
    append: bool = False,
    start_index: int | None = None,
) -> list[PrimitiveSampleMetadata]:
    seed_value = config.get("seed", 42) if seed is None else seed
    set_global_seed(seed_value)

    logger = configure_logging("outputs/logs/generate_primitives.log")
    logger.info("Generating %s primitive samples", count)

    param_ranges = {key: tuple(value) for key, value in config.get("parameter_ranges", DEFAULT_PARAM_RANGES).items()}
    probabilities = config.get("shape_probabilities", {shape: 1.0 for shape in SHAPE_TYPES})

    if output_dir:
        output_root = ensure_directory(output_dir)
        metadata_dir = ensure_directory(output_root / "metadata")
        stl_dir = ensure_directory(output_root / "stl")
        preview_dir = ensure_directory(output_root / "previews")
    else:
        directories = config.get("directories", {})
        metadata_dir = ensure_directory(directories.get("metadata_dir", "data/metadata"))
        stl_dir = ensure_directory(directories.get("stl_dir", "data/stl"))
        preview_dir = ensure_directory(directories.get("preview_dir", "data/previews"))

    render_flag = config.get("render_previews", True) if render_previews is None else render_previews
    metadata_jsonl_path = metadata_dir / config.get("metadata_jsonl_name", "primitive_metadata.jsonl")
    metadata_csv_path = metadata_dir / config.get("metadata_csv_name", "primitive_metadata.csv")
    prompt_selection = config.get("prompt_selection", {})
    descriptive_bias = float(prompt_selection.get("descriptive_bias", 0.75))
    force_descriptive = bool(prompt_selection.get("force_descriptive", False))
    sampling_profile = str(config.get("sampling_profile", "balanced"))

    existing_rows: list[dict] = []
    if append and metadata_csv_path.exists():
        existing_rows = pd.read_csv(metadata_csv_path).to_dict(orient="records")
    if not append and metadata_jsonl_path.exists():
        metadata_jsonl_path.unlink()

    next_index = start_index if start_index is not None else (_next_sample_index(metadata_dir) if append else 1)
    rows: list[dict] = list(existing_rows)
    records: list[PrimitiveSampleMetadata] = []

    for index in range(count):
        sample_id = f"primitive_{next_index + index:06d}"
        shape_type = weighted_choice(probabilities)
        params = sample_shape_params(shape_type, param_ranges, sampling_profile=sampling_profile)
        prompt_variants = generate_prompt_variants(shape_type, params, param_ranges)
        prompt = choose_prompt(prompt_variants, descriptive_bias=descriptive_bias, force_descriptive=force_descriptive)

        mesh = build_primitive_mesh(shape_type, params)
        validation = validate_mesh(mesh, **config.get("mesh_validation", {}))
        if not validation.valid:
            logger.warning("Skipping invalid mesh for %s: %s", sample_id, validation.reasons)
            continue

        stl_path = export_mesh_to_stl(mesh, stl_dir / f"{sample_id}.stl")
        preview_path = None
        if render_flag:
            preview_path = render_mesh_preview(mesh, preview_dir / f"{sample_id}.png", title=prompt)

        metadata = build_metadata_row(
            sample_id=sample_id,
            shape_type=shape_type,
            prompt=prompt,
            prompt_variants=prompt_variants,
            params=params,
            stl_path=Path(stl_path).as_posix(),
            preview_path=Path(preview_path).as_posix() if preview_path else None,
            valid_mesh=validation.valid,
        )
        record_dict = metadata.model_dump()
        write_json(metadata_dir / f"{sample_id}.json", record_dict)
        append_jsonl(metadata_jsonl_path, record_dict)
        rows.append(
            {
                "id": metadata.id,
                "shape_type": metadata.shape_type,
                "prompt": metadata.prompt,
                "prompt_variants": json.dumps(metadata.prompt_variants),
                "params": json.dumps(metadata.params),
                "shared_param_vector": json.dumps(metadata.shared_param_vector),
                "param_mask": json.dumps(metadata.param_mask),
                "stl_path": metadata.stl_path,
                "preview_path": metadata.preview_path,
                "valid_mesh": metadata.valid_mesh,
            }
        )
        records.append(metadata)

    pd.DataFrame(rows).to_csv(metadata_csv_path, index=False)
    logger.info("Wrote %s valid samples to %s", len(records), metadata_csv_path)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate primitive STL dataset")
    parser.add_argument("--config", default="configs/dataset_config.yaml")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--render-previews", action="store_true")
    parser.add_argument("--no-render-previews", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    render_override = None
    if args.render_previews:
        render_override = True
    if args.no_render_previews:
        render_override = False
    count = args.count if args.count is not None else int(config.get("count", 1000))
    generate_dataset(
        count=count,
        config=config,
        output_dir=args.output_dir,
        seed=args.seed,
        render_previews=render_override,
        append=args.append,
        start_index=args.start_index,
    )


if __name__ == "__main__":
    main()
