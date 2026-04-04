"""Generate a baseline composite-shape dataset with additive operation sequences."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.data_generation.composite_prompt_library import sample_composite_prompt
from src.geometry.composite_builder import build_composite_mesh
from src.geometry.mesh_validator import validate_mesh
from src.geometry.stl_exporter import export_mesh_to_stl
from src.schemas.composite_schema import CompositeOperation, CompositeSampleMetadata
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory, write_json
from src.utils.logging_utils import configure_logging
from src.utils.random_utils import set_global_seed


def _translate(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> dict[str, float]:
    return {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)}


def _uniform(low: float, high: float) -> float:
    return round(random.uniform(low, high), 3)


PAIR_LAYOUT_RECIPES = {
    "dual_cylinders",
    "dual_spheres_base",
    "sphere_bridge",
    "arch_posts",
    "side_spheres_bar",
    "stepped_pyramid_pair",
    "pyramid_pair",
    "cylinder_bridge",
    "pyramid_bridge",
    "tower_bridge",
    "capped_arch_posts",
    "stepped_pyramid_bridge",
}

LAYOUT_VARIANT_WEIGHTS = {
    "canonical": 0.3,
    "left_shifted": 0.15,
    "right_shifted": 0.15,
    "front_shifted": 0.12,
    "rear_shifted": 0.12,
    "wide_span": 0.08,
    "narrow_span": 0.08,
}

LAYOUT_VARIANT_NAMES = tuple(LAYOUT_VARIANT_WEIGHTS.keys())


def _positioned_operations(operations: list[dict]) -> list[dict]:
    return [
        operation
        for operation in operations
        if operation["op"].startswith("add_") or operation["op"] == "translate"
    ]


def _apply_global_offset(operations: list[dict], *, dx: float = 0.0, dz: float = 0.0) -> list[dict]:
    adjusted = json.loads(json.dumps(operations))
    for operation in adjusted:
        if not (operation["op"].startswith("add_") or operation["op"] == "translate"):
            continue
        transform = operation.setdefault("transform", {})
        transform["x"] = round(float(transform.get("x", 0.0)) + dx, 3)
        transform["z"] = round(float(transform.get("z", 0.0)) + dz, 3)
    return adjusted


def _apply_span_scale(operations: list[dict], *, scale: float) -> list[dict]:
    adjusted = json.loads(json.dumps(operations))
    positioned = _positioned_operations(adjusted)
    if not positioned:
        return adjusted
    anchor_x = sum(float(operation.get("transform", {}).get("x", 0.0)) for operation in positioned) / len(positioned)
    for operation in adjusted:
        if not (operation["op"].startswith("add_") or operation["op"] == "translate"):
            continue
        transform = operation.setdefault("transform", {})
        current_x = float(transform.get("x", 0.0))
        if abs(current_x - anchor_x) < 1.0:
            continue
        transform["x"] = round(anchor_x + ((current_x - anchor_x) * scale), 3)
    return adjusted


def _decorate_prompt(prompt: str, prompt_split: str, layout_variant: str) -> str:
    if layout_variant == "canonical":
        return prompt
    if prompt_split == "heldout":
        suffixes = {
            "left_shifted": " positioned toward the left side",
            "right_shifted": " positioned toward the right side",
            "front_shifted": " positioned toward the front",
            "rear_shifted": " positioned toward the back",
            "wide_span": " with a wide gap between the side supports",
            "narrow_span": " with a narrow gap between the side supports",
        }
        return f"{prompt}{suffixes[layout_variant]}"

    prefixes = {
        "left_shifted": "left-positioned",
        "right_shifted": "right-positioned",
        "front_shifted": "front-positioned",
        "rear_shifted": "rear-positioned",
        "wide_span": "wide-span",
        "narrow_span": "narrow-span",
    }
    return f"{prefixes[layout_variant]} {prompt}"


def _resolved_layout_variant_weights(layout_variant_weights: dict[str, float] | None = None) -> dict[str, float]:
    resolved = dict(LAYOUT_VARIANT_WEIGHTS)
    if layout_variant_weights:
        for key, value in layout_variant_weights.items():
            if key not in resolved:
                continue
            resolved[key] = max(0.0, float(value))
    if sum(resolved.values()) <= 0.0:
        return dict(LAYOUT_VARIANT_WEIGHTS)
    return resolved


def _resolved_recipe_weights(recipe_weights: dict[str, float] | None = None) -> dict[str, float]:
    resolved = {name: 1.0 for name, _ in RECIPE_BUILDERS}
    if recipe_weights:
        for key, value in recipe_weights.items():
            if key not in resolved:
                continue
            resolved[key] = max(0.0, float(value))
    if sum(resolved.values()) <= 0.0:
        return {name: 1.0 for name, _ in RECIPE_BUILDERS}
    return resolved


def _select_recipe_builder(recipe_weights: dict[str, float] | None = None):
    resolved_weights = _resolved_recipe_weights(recipe_weights)
    builder_names = [name for name, _ in RECIPE_BUILDERS]
    builder_weights = [resolved_weights[name] for name in builder_names]
    _, builder = random.choices(RECIPE_BUILDERS, weights=builder_weights, k=1)[0]
    return builder


def _sample_layout_variant(recipe_name: str, *, layout_variant_weights: dict[str, float] | None = None) -> str:
    resolved_weights = _resolved_layout_variant_weights(layout_variant_weights)
    candidates = {
        key: value
        for key, value in resolved_weights.items()
        if key == "canonical" or recipe_name in PAIR_LAYOUT_RECIPES or key not in {"wide_span", "narrow_span"}
    }
    variant_names = list(candidates)
    variant_weights = list(candidates.values())
    return random.choices(variant_names, weights=variant_weights, k=1)[0]


def _apply_layout_variant(
    recipe_name: str,
    prompt: str,
    prompt_split: str,
    operations: list[dict],
    *,
    layout_variant_weights: dict[str, float] | None = None,
) -> tuple[str, str, list[dict]]:
    layout_variant = _sample_layout_variant(recipe_name, layout_variant_weights=layout_variant_weights)
    adjusted_operations = operations
    if layout_variant == "left_shifted":
        adjusted_operations = _apply_global_offset(operations, dx=_uniform(-10.0, -5.0))
    elif layout_variant == "right_shifted":
        adjusted_operations = _apply_global_offset(operations, dx=_uniform(5.0, 10.0))
    elif layout_variant == "front_shifted":
        adjusted_operations = _apply_global_offset(operations, dz=_uniform(5.0, 10.0))
    elif layout_variant == "rear_shifted":
        adjusted_operations = _apply_global_offset(operations, dz=_uniform(-10.0, -5.0))
    elif layout_variant == "wide_span":
        adjusted_operations = _apply_span_scale(operations, scale=_uniform(1.2, 1.4))
    elif layout_variant == "narrow_span":
        adjusted_operations = _apply_span_scale(operations, scale=_uniform(0.72, 0.88))

    return _decorate_prompt(prompt, prompt_split, layout_variant), layout_variant, adjusted_operations


def _recipe_stacked_tower(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(16.0, 28.0)
    base_height = _uniform(8.0, 14.0)
    pillar_radius = _uniform(5.0, 10.0)
    pillar_height = _uniform(18.0, 32.0)
    sphere_radius = _uniform(6.0, 10.0)
    prompt, prompt_split = sample_composite_prompt("stacked_tower", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cube", "params": {"width": base_width}, "transform": _translate()},
        {"op": "scale", "params": {"sx": 1.6, "sy": base_height / base_width, "sz": 1.6}, "transform": _translate()},
        {"op": "add_cylinder", "params": {"radius": pillar_radius, "height": pillar_height}, "transform": _translate(0.0, base_height / 2.0 + pillar_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(0.0, base_height / 2.0 + pillar_height + sphere_radius, 0.0)},
    ]
    return "stacked_tower", prompt, prompt_split, operations


def _recipe_offset_dual_cylinders(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(18.0, 26.0)
    base_height = _uniform(6.0, 10.0)
    cylinder_radius = _uniform(4.0, 7.0)
    cylinder_height = _uniform(12.0, 24.0)
    offset = _uniform(8.0, 12.0)
    prompt, prompt_split = sample_composite_prompt("dual_cylinders", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cube", "params": {"width": base_width}, "transform": _translate()},
        {"op": "scale", "params": {"sx": 2.0, "sy": base_height / base_width, "sz": 1.2}, "transform": _translate()},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(-offset, base_height / 2.0 + cylinder_height / 2.0, 0.0)},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(offset, base_height / 2.0 + cylinder_height / 2.0, 0.0)},
    ]
    return "dual_cylinders", prompt, prompt_split, operations


def _recipe_wide_base_sphere(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(16.0, 26.0)
    base_height = _uniform(6.0, 12.0)
    sphere_radius = _uniform(8.0, 12.0)
    prompt, prompt_split = sample_composite_prompt("sphere_on_base", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cube", "params": {"width": base_width}, "transform": _translate()},
        {"op": "scale", "params": {"sx": 2.2, "sy": base_height / base_width, "sz": 2.2}, "transform": _translate()},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(0.0, base_height / 2.0 + sphere_radius, 0.0)},
    ]
    return "sphere_on_base", prompt, prompt_split, operations


def _recipe_dual_spheres_base(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(18.0, 28.0)
    base_height = _uniform(6.0, 10.0)
    sphere_radius = _uniform(5.0, 8.0)
    offset = _uniform(10.0, 15.0)
    prompt, prompt_split = sample_composite_prompt("dual_spheres_base", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": base_width * 1.9, "height": base_height, "depth": base_width * 1.3}, "transform": _translate()},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(-offset, base_height / 2.0 + sphere_radius, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(offset, base_height / 2.0 + sphere_radius, 0.0)},
    ]
    return "dual_spheres_base", prompt, prompt_split, operations


def _recipe_offset_blocks(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower_width = _uniform(14.0, 22.0)
    upper_width = _uniform(10.0, 18.0)
    lower_height = _uniform(8.0, 14.0)
    upper_height = _uniform(10.0, 16.0)
    offset = _uniform(6.0, 12.0)
    prompt, prompt_split = sample_composite_prompt("offset_blocks", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cube", "params": {"width": lower_width}, "transform": _translate()},
        {"op": "scale", "params": {"sx": 1.8, "sy": lower_height / lower_width, "sz": 1.3}, "transform": _translate()},
        {"op": "add_cube", "params": {"width": upper_width}, "transform": _translate(offset, lower_height / 2.0 + upper_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 1.2, "sy": upper_height / upper_width, "sz": 1.2}, "transform": _translate()},
    ]
    return "offset_blocks", prompt, prompt_split, operations


def _recipe_sphere_pair_bridge(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    sphere_radius = _uniform(7.5, 11.5)
    bridge_width = _uniform(11.0, 16.0)
    bridge_height = _uniform(2.4, 3.8)
    offset = _uniform(17.0, 23.0)
    prompt, prompt_split = sample_composite_prompt("sphere_bridge", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(-offset, sphere_radius, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(offset, sphere_radius, 0.0)},
        {"op": "add_cube", "params": {"width": bridge_width}, "transform": _translate(0.0, sphere_radius * 2.55 + bridge_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 3.1, "sy": bridge_height / bridge_width, "sz": 0.38}, "transform": _translate()},
    ]
    return "sphere_bridge", prompt, prompt_split, operations


def _recipe_arch_posts(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    post_width = _uniform(8.0, 12.0)
    post_height = _uniform(18.0, 28.0)
    beam_width = _uniform(12.0, 18.0)
    span = _uniform(10.0, 15.0)
    prompt, prompt_split = sample_composite_prompt("arch_posts", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cube", "params": {"width": post_width}, "transform": _translate()},
        {"op": "scale", "params": {"sx": 0.6, "sy": post_height / post_width, "sz": 0.8}, "transform": _translate()},
        {"op": "translate", "params": {}, "transform": _translate(-span, post_height / 2.0, 0.0)},
        {"op": "add_cube", "params": {"width": post_width}, "transform": _translate(span, post_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 0.6, "sy": post_height / post_width, "sz": 0.8}, "transform": _translate()},
        {"op": "add_cube", "params": {"width": beam_width}, "transform": _translate(0.0, post_height + 4.0, 0.0)},
        {"op": "scale", "params": {"sx": 2.4, "sy": 0.35, "sz": 0.8}, "transform": _translate()},
    ]
    return "arch_posts", prompt, prompt_split, operations


def _recipe_ramp_base_tower(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    wedge_width = _uniform(14.0, 22.0)
    wedge_height = _uniform(8.0, 14.0)
    cylinder_radius = _uniform(4.0, 7.0)
    cylinder_height = _uniform(16.0, 26.0)
    prompt, prompt_split = sample_composite_prompt("ramp_tower", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_wedge", "params": {"width": wedge_width, "depth": wedge_width * 1.3, "height": wedge_height}, "transform": _translate()},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(wedge_width * 0.15, wedge_height / 2.0 + cylinder_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": cylinder_radius + 1.5}, "transform": _translate(wedge_width * 0.15, wedge_height / 2.0 + cylinder_height + cylinder_radius + 1.5, 0.0)},
    ]
    return "ramp_tower", prompt, prompt_split, operations


def _recipe_pyramid_on_platform(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(18.0, 24.0)
    base_height = _uniform(7.0, 11.0)
    base_depth = _uniform(14.0, 20.0)
    pyramid_width = _uniform(11.0, 15.0)
    pyramid_height = _uniform(16.0, 24.0)
    prompt, prompt_split = sample_composite_prompt("pyramid_platform", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": base_width * 1.45, "height": base_height, "depth": base_depth}, "transform": _translate()},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(0.0, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
    ]
    return "pyramid_platform", prompt, prompt_split, operations


def _recipe_side_spheres_bar(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    bar_width = _uniform(12.0, 18.0)
    sphere_radius = _uniform(3.2, 5.0)
    height = _uniform(15.0, 21.0)
    post_width = _uniform(4.0, 5.5)
    bar_height = _uniform(2.2, 3.4)
    offset = max((bar_width * 1.45) / 2.0 + (sphere_radius * 0.95), _uniform(10.0, 13.5))
    post_height = height - (bar_height / 2.0) + _uniform(0.6, 1.4)
    prompt, prompt_split = sample_composite_prompt("side_spheres_bar", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": bar_width * 1.45, "height": bar_height, "depth": bar_width * 0.28}, "transform": _translate(0.0, height, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(-offset, height, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(offset, height, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": post_width, "height": post_height, "depth": post_width}, "transform": _translate(0.0, post_height / 2.0, 0.0)},
    ]
    return "side_spheres_bar", prompt, prompt_split, operations


def _recipe_stepped_platform(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower = _uniform(16.0, 24.0)
    upper = _uniform(12.0, 18.0)
    top = _uniform(8.0, 12.0)
    lower_h = _uniform(5.0, 8.0)
    upper_h = _uniform(5.0, 8.0)
    top_h = _uniform(5.0, 8.0)
    prompt, prompt_split = sample_composite_prompt("stepped_platform", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": lower * 2.0, "height": lower_h, "depth": lower * 1.4}, "transform": _translate()},
        {"op": "add_rectangular_prism", "params": {"width": upper * 1.7, "height": upper_h, "depth": upper * 1.2}, "transform": _translate(0.0, lower_h / 2.0 + upper_h / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": top * 1.4, "height": top_h, "depth": top * 1.0}, "transform": _translate(0.0, lower_h + upper_h / 2.0 + top_h / 2.0, 0.0)},
    ]
    return "stepped_platform", prompt, prompt_split, operations


def _recipe_stepped_pyramid(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower = _uniform(16.0, 24.0)
    upper = _uniform(12.0, 18.0)
    top = _uniform(7.0, 10.0)
    lower_h = _uniform(5.0, 8.0)
    upper_h = _uniform(5.0, 8.0)
    top_h = _uniform(4.5, 7.5)
    pyramid_width = _uniform(11.0, 15.0)
    pyramid_height = _uniform(13.0, 19.0)
    prompt, prompt_split = sample_composite_prompt("stepped_pyramid", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": lower * 2.0, "height": lower_h, "depth": lower * 1.4}, "transform": _translate()},
        {"op": "add_rectangular_prism", "params": {"width": upper * 1.7, "height": upper_h, "depth": upper * 1.2}, "transform": _translate(0.0, lower_h / 2.0 + upper_h / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": top * 1.25, "height": top_h, "depth": top * 0.9}, "transform": _translate(0.0, lower_h + upper_h / 2.0 + top_h / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(0.0, lower_h + upper_h + top_h / 2.0 + pyramid_height / 2.0, 0.0)},
    ]
    return "stepped_pyramid", prompt, prompt_split, operations


def _recipe_stepped_pyramid_pair(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower = _uniform(16.0, 24.0)
    upper = _uniform(12.0, 18.0)
    top = _uniform(9.0, 13.0)
    lower_h = _uniform(5.0, 8.0)
    upper_h = _uniform(5.0, 8.0)
    top_h = _uniform(4.0, 7.0)
    pyramid_width = _uniform(7.5, 10.5)
    pyramid_height = _uniform(8.5, 12.5)
    offset = _uniform(10.0, 14.0)
    prompt, prompt_split = sample_composite_prompt("stepped_pyramid_pair", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": lower * 2.1, "height": lower_h, "depth": lower * 1.4}, "transform": _translate()},
        {"op": "add_rectangular_prism", "params": {"width": upper * 1.8, "height": upper_h, "depth": upper * 1.2}, "transform": _translate(0.0, lower_h / 2.0 + upper_h / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": top * 1.8, "height": top_h, "depth": top * 1.05}, "transform": _translate(0.0, lower_h + upper_h / 2.0 + top_h / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(-offset, lower_h + upper_h + top_h / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(offset, lower_h + upper_h + top_h / 2.0 + pyramid_height / 2.0, 0.0)},
    ]
    return "stepped_pyramid_pair", prompt, prompt_split, operations


def _recipe_offset_pyramid_pair(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    pyramid_width = _uniform(8.5, 13.0)
    pyramid_height = _uniform(10.0, 16.0)
    offset = _uniform(12.0, 18.0)
    base_height = _uniform(5.0, 7.0)
    prompt, prompt_split = sample_composite_prompt("pyramid_pair", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": offset * 3.3, "height": base_height, "depth": offset * 1.15}, "transform": _translate()},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(-offset, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(offset, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
    ]
    return "pyramid_pair", prompt, prompt_split, operations


def _recipe_cylinder_bridge(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    cylinder_radius = _uniform(4.0, 7.0)
    cylinder_height = _uniform(16.0, 26.0)
    bridge_width = _uniform(12.0, 18.0)
    bridge_height = _uniform(4.0, 6.0)
    offset = _uniform(10.0, 15.0)
    prompt, prompt_split = sample_composite_prompt("cylinder_bridge", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(-offset, cylinder_height / 2.0, 0.0)},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(offset, cylinder_height / 2.0, 0.0)},
        {"op": "add_cube", "params": {"width": bridge_width}, "transform": _translate(0.0, cylinder_height + bridge_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 2.2, "sy": bridge_height / bridge_width, "sz": 0.7}, "transform": _translate()},
    ]
    return "cylinder_bridge", prompt, prompt_split, operations


def _recipe_pyramid_tower(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(18.0, 26.0)
    base_height = _uniform(6.0, 10.0)
    pyramid_width = _uniform(12.0, 18.0)
    pyramid_height = _uniform(16.0, 24.0)
    sphere_radius = _uniform(4.0, 7.0)
    prompt, prompt_split = sample_composite_prompt("pyramid_tower", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": base_width * 1.7, "height": base_height, "depth": base_width * 1.4}, "transform": _translate()},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(0.0, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(0.0, base_height / 2.0 + pyramid_height + sphere_radius, 0.0)},
    ]
    return "pyramid_tower", prompt, prompt_split, operations


def _recipe_stepped_tower(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower = _uniform(16.0, 24.0)
    middle = _uniform(12.0, 18.0)
    top = _uniform(8.0, 12.0)
    lower_h = _uniform(5.0, 8.0)
    middle_h = _uniform(5.0, 8.0)
    top_h = _uniform(4.0, 7.0)
    cylinder_radius = _uniform(4.0, 7.0)
    cylinder_height = _uniform(14.0, 24.0)
    sphere_radius = _uniform(5.0, 8.0)
    prompt, prompt_split = sample_composite_prompt("stepped_tower", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": lower * 2.0, "height": lower_h, "depth": lower * 1.4}, "transform": _translate()},
        {"op": "add_rectangular_prism", "params": {"width": middle * 1.7, "height": middle_h, "depth": middle * 1.2}, "transform": _translate(0.0, lower_h / 2.0 + middle_h / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": top * 1.4, "height": top_h, "depth": top * 1.0}, "transform": _translate(0.0, lower_h + middle_h / 2.0 + top_h / 2.0, 0.0)},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(0.0, lower_h + middle_h + top_h / 2.0 + cylinder_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(0.0, lower_h + middle_h + top_h / 2.0 + cylinder_height + sphere_radius, 0.0)},
    ]
    return "stepped_tower", prompt, prompt_split, operations


def _recipe_pyramid_bridge(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(18.0, 28.0)
    base_height = _uniform(5.0, 8.0)
    pyramid_width = _uniform(10.0, 15.0)
    pyramid_height = _uniform(12.0, 18.0)
    beam_width = _uniform(12.0, 18.0)
    beam_height = _uniform(4.0, 6.0)
    offset = _uniform(10.0, 15.0)
    prompt, prompt_split = sample_composite_prompt("pyramid_bridge", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": base_width * 2.0, "height": base_height, "depth": base_width * 1.3}, "transform": _translate()},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(-offset, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(offset, base_height / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_cube", "params": {"width": beam_width}, "transform": _translate(0.0, base_height + pyramid_height + beam_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 2.1, "sy": beam_height / beam_width, "sz": 0.7}, "transform": _translate()},
    ]
    return "pyramid_bridge", prompt, prompt_split, operations


def _recipe_tower_bridge(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    base_width = _uniform(22.0, 32.0)
    base_height = _uniform(7.0, 11.0)
    cylinder_radius = _uniform(4.5, 7.0)
    cylinder_height = _uniform(20.0, 30.0)
    sphere_radius = _uniform(3.2, 4.8)
    beam_width = _uniform(12.0, 16.0)
    beam_height = _uniform(3.2, 4.8)
    offset = _uniform(12.0, 16.0)
    prompt, prompt_split = sample_composite_prompt("tower_bridge", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": base_width * 2.25, "height": base_height, "depth": base_width * 1.35}, "transform": _translate()},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(-offset, base_height / 2.0 + cylinder_height / 2.0, 0.0)},
        {"op": "add_cylinder", "params": {"radius": cylinder_radius, "height": cylinder_height}, "transform": _translate(offset, base_height / 2.0 + cylinder_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(-offset, base_height / 2.0 + cylinder_height + sphere_radius, 0.0)},
        {"op": "add_sphere", "params": {"radius": sphere_radius}, "transform": _translate(offset, base_height / 2.0 + cylinder_height + sphere_radius, 0.0)},
        {"op": "add_cube", "params": {"width": beam_width}, "transform": _translate(0.0, base_height / 2.0 + cylinder_height + (sphere_radius * 2.35) + beam_height / 2.0 + 0.8, 0.0)},
        {"op": "scale", "params": {"sx": 2.3, "sy": beam_height / beam_width, "sz": 0.62}, "transform": _translate()},
    ]
    return "tower_bridge", prompt, prompt_split, operations


def _recipe_capped_arch_posts(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    post_width = _uniform(9.0, 12.0)
    post_height = _uniform(20.0, 26.0)
    post_depth = _uniform(8.0, 11.0)
    cap_radius = _uniform(2.6, 3.8)
    beam_width = _uniform(10.0, 14.0)
    beam_height = _uniform(4.8, 6.2)
    span = _uniform(8.0, 10.5)
    prompt, prompt_split = sample_composite_prompt("capped_arch_posts", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": post_width, "height": post_height, "depth": post_depth}, "transform": _translate(-span, post_height / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": post_width, "height": post_height, "depth": post_depth}, "transform": _translate(span, post_height / 2.0, 0.0)},
        {"op": "add_sphere", "params": {"radius": cap_radius}, "transform": _translate(-span, post_height + cap_radius, 0.0)},
        {"op": "add_sphere", "params": {"radius": cap_radius}, "transform": _translate(span, post_height + cap_radius, 0.0)},
        {"op": "add_cube", "params": {"width": beam_width}, "transform": _translate(0.0, post_height + (cap_radius * 1.55) + beam_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 1.75, "sy": beam_height / beam_width, "sz": (post_depth * 0.9) / beam_width}, "transform": _translate()},
    ]
    return "capped_arch_posts", prompt, prompt_split, operations


def _recipe_stepped_pyramid_bridge(*, include_heldout_prompts: bool, heldout_probability: float) -> tuple[str, str, str, list[dict]]:
    lower = _uniform(16.0, 24.0)
    upper = _uniform(12.0, 18.0)
    top = _uniform(9.0, 13.0)
    lower_h = _uniform(5.0, 8.0)
    upper_h = _uniform(5.0, 8.0)
    top_h = _uniform(4.0, 6.0)
    pyramid_width = _uniform(7.5, 10.5)
    pyramid_height = _uniform(8.5, 12.5)
    beam_width = _uniform(11.0, 15.0)
    beam_height = _uniform(5.0, 7.0)
    offset = _uniform(10.0, 14.0)
    prompt, prompt_split = sample_composite_prompt("stepped_pyramid_bridge", include_heldout=include_heldout_prompts, heldout_probability=heldout_probability)
    operations = [
        {"op": "add_rectangular_prism", "params": {"width": lower * 2.1, "height": lower_h, "depth": lower * 1.4}, "transform": _translate()},
        {"op": "add_rectangular_prism", "params": {"width": upper * 1.8, "height": upper_h, "depth": upper * 1.2}, "transform": _translate(0.0, lower_h / 2.0 + upper_h / 2.0, 0.0)},
        {"op": "add_rectangular_prism", "params": {"width": top * 1.8, "height": top_h, "depth": top * 1.05}, "transform": _translate(0.0, lower_h + upper_h / 2.0 + top_h / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(-offset, lower_h + upper_h + top_h / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_pyramid", "params": {"width": pyramid_width, "depth": pyramid_width, "height": pyramid_height}, "transform": _translate(offset, lower_h + upper_h + top_h / 2.0 + pyramid_height / 2.0, 0.0)},
        {"op": "add_cube", "params": {"width": beam_width}, "transform": _translate(0.0, lower_h + upper_h + top_h + pyramid_height + beam_height / 2.0, 0.0)},
        {"op": "scale", "params": {"sx": 2.3, "sy": beam_height / beam_width, "sz": (top * 0.7) / beam_width}, "transform": _translate()},
    ]
    return "stepped_pyramid_bridge", prompt, prompt_split, operations


RECIPE_BUILDERS = [
    ("stacked_tower", _recipe_stacked_tower),
    ("dual_cylinders", _recipe_offset_dual_cylinders),
    ("sphere_on_base", _recipe_wide_base_sphere),
    ("dual_spheres_base", _recipe_dual_spheres_base),
    ("offset_blocks", _recipe_offset_blocks),
    ("sphere_bridge", _recipe_sphere_pair_bridge),
    ("arch_posts", _recipe_arch_posts),
    ("ramp_tower", _recipe_ramp_base_tower),
    ("pyramid_platform", _recipe_pyramid_on_platform),
    ("side_spheres_bar", _recipe_side_spheres_bar),
    ("stepped_platform", _recipe_stepped_platform),
    ("stepped_pyramid", _recipe_stepped_pyramid),
    ("stepped_pyramid_pair", _recipe_stepped_pyramid_pair),
    ("pyramid_pair", _recipe_offset_pyramid_pair),
    ("cylinder_bridge", _recipe_cylinder_bridge),
    ("pyramid_tower", _recipe_pyramid_tower),
    ("stepped_tower", _recipe_stepped_tower),
    ("pyramid_bridge", _recipe_pyramid_bridge),
    ("tower_bridge", _recipe_tower_bridge),
    ("capped_arch_posts", _recipe_capped_arch_posts),
    ("stepped_pyramid_bridge", _recipe_stepped_pyramid_bridge),
]


def _metadata_dirs(output_root: Path) -> tuple[Path, Path]:
    metadata_dir = ensure_directory(output_root / "metadata")
    stl_dir = ensure_directory(output_root / "stl")
    return metadata_dir, stl_dir


def _load_existing_payloads(metadata_dir: Path) -> list[dict]:
    payloads: list[dict] = []
    for path in sorted(metadata_dir.glob("composite_*.json")):
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    return payloads


def _rows_from_payloads(payloads: list[dict]) -> list[dict]:
    return [
        {
            "id": payload["id"],
            "recipe_name": payload["recipe_name"],
            "prompt": payload["prompt"],
            "prompt_split": payload.get("prompt_split", "train"),
            "layout_variant": payload.get("layout_variant", "canonical"),
            "operations": json.dumps(payload["operations"]),
            "stl_path": payload["stl_path"],
            "valid_mesh": payload["valid_mesh"],
        }
        for payload in payloads
    ]


def _max_existing_index(payloads: list[dict]) -> int:
    if not payloads:
        return 0
    return max(int(str(payload["id"]).split("_")[-1]) for payload in payloads)


def _write_jsonl(path: Path, payloads: list[dict]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(json.dumps(payload))
            handle.write("\n")


def generate_composite_examples(
    count: int,
    output_dir: str | Path,
    seed: int = 42,
    *,
    append: bool = False,
    include_heldout_prompts: bool = True,
    heldout_probability: float = 0.2,
    layout_variant_weights: dict[str, float] | None = None,
    recipe_weights: dict[str, float] | None = None,
) -> list[CompositeSampleMetadata]:
    logger = configure_logging("outputs/logs/generate_composite_shapes.log")
    output_root = ensure_directory(output_dir)
    metadata_dir, stl_dir = _metadata_dirs(output_root)
    jsonl_path = metadata_dir / "composite_metadata.jsonl"
    csv_path = metadata_dir / "composite_metadata.csv"
    existing_payloads = _load_existing_payloads(metadata_dir) if append else []
    set_global_seed(seed + _max_existing_index(existing_payloads))

    all_payloads = list(existing_payloads)
    records: list[CompositeSampleMetadata] = []

    for index in range(count):
        recipe_name, prompt, prompt_split, operations = _select_recipe_builder(recipe_weights)(
            include_heldout_prompts=include_heldout_prompts,
            heldout_probability=heldout_probability,
        )
        prompt, layout_variant, operations = _apply_layout_variant(
            recipe_name,
            prompt,
            prompt_split,
            operations,
            layout_variant_weights=layout_variant_weights,
        )
        sample_id = f"composite_{_max_existing_index(all_payloads) + 1:06d}"
        mesh = build_composite_mesh(operations)
        validation = validate_mesh(mesh, require_watertight=False, max_triangles=30000, max_extent=200.0)
        if not validation.valid:
            logger.warning("Skipping invalid composite %s: %s", sample_id, validation.reasons)
            continue

        stl_path = export_mesh_to_stl(mesh, stl_dir / f"{sample_id}.stl")
        metadata = CompositeSampleMetadata(
            id=sample_id,
            recipe_name=recipe_name,
            prompt=prompt,
            prompt_split=prompt_split,
            layout_variant=layout_variant,
            operations=[CompositeOperation(**operation) for operation in operations],
            stl_path=Path(stl_path).as_posix(),
            valid_mesh=True,
        )
        payload = metadata.model_dump()
        write_json(metadata_dir / f"{sample_id}.json", payload)
        all_payloads.append(payload)
        records.append(metadata)

    _write_jsonl(jsonl_path, all_payloads)
    pd.DataFrame(_rows_from_payloads(all_payloads)).to_csv(csv_path, index=False)
    logger.info(
        "%s %s composite samples; dataset now has %s rows at %s",
        "Appended" if append else "Wrote",
        len(records),
        len(all_payloads),
        csv_path,
    )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate baseline composite dataset")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    count = args.count if args.count is not None else int(config.get("count", 500))
    generate_composite_examples(
        count=count,
        output_dir=args.output_dir or config.get("output_dir", "data/composite"),
        seed=int(config.get("seed", 42)),
        append=args.append,
        include_heldout_prompts=bool(config.get("include_heldout_prompts", True)),
        heldout_probability=float(config.get("heldout_prompt_probability", 0.2)),
        layout_variant_weights=config.get("layout_variant_weights"),
        recipe_weights=config.get("recipe_weights"),
    )


if __name__ == "__main__":
    main()
