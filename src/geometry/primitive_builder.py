"""Deterministic primitive reconstruction from predicted parameters."""

from __future__ import annotations

from dataclasses import dataclass
import re

import trimesh

from src.data_generation.shape_factories import (
    make_cone,
    make_cube,
    make_cylinder,
    make_pyramid,
    make_rect_prism,
    make_sphere,
    make_torus,
    make_wedge,
)
from src.utils.constants import DEFAULT_PARAM_RANGES, SHARED_PARAM_ORDER, SHAPE_PARAM_MAP


@dataclass(slots=True)
class PrimitiveBuildResult:
    shape_type: str
    params: dict[str, float]
    mesh: trimesh.Trimesh


TOKEN_PATTERN = re.compile(r"[a-zA-Z_]+")


def clamp_value(name: str, value: float, ranges: dict[str, tuple[float, float]] | None = None) -> float:
    low, high = (ranges or DEFAULT_PARAM_RANGES)[name]
    return max(low, min(high, float(value)))


def shared_vector_to_params(shape_type: str, shared_param_vector: list[float]) -> dict[str, float]:
    param_lookup = dict(zip(SHARED_PARAM_ORDER, shared_param_vector, strict=True))
    params = {name: param_lookup[name] for name in SHAPE_PARAM_MAP[shape_type]}
    if shape_type == "torus" and params["inner_radius"] >= params["outer_radius"]:
        params["inner_radius"] = max(0.5, params["outer_radius"] * 0.5)
    return params


def clamp_params(shape_type: str, params: dict[str, float], ranges: dict[str, tuple[float, float]] | None = None) -> dict[str, float]:
    clamped = {name: clamp_value(name, value, ranges) for name, value in params.items()}
    if shape_type == "torus" and clamped["inner_radius"] >= clamped["outer_radius"]:
        clamped["inner_radius"] = max(0.5, clamped["outer_radius"] * 0.6)
    return clamped


def _target_for_band(name: str, mode: str, ranges: dict[str, tuple[float, float]]) -> float:
    low, high = ranges[name]
    span = high - low
    if mode == "low":
        return low + 0.2 * span
    return low + 0.8 * span


def _blend(current: float, target: float, strength: float = 0.8) -> float:
    return current * (1.0 - strength) + target * strength


def apply_prompt_semantics(
    shape_type: str,
    params: dict[str, float],
    prompt: str,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    ranges = ranges or DEFAULT_PARAM_RANGES
    adjusted = dict(params)
    tokens = set(TOKEN_PATTERN.findall(prompt.lower()))

    if "small" in tokens:
        for name in adjusted:
            adjusted[name] = _blend(adjusted[name], _target_for_band(name, "low", ranges))
    if "large" in tokens:
        for name in adjusted:
            adjusted[name] = _blend(adjusted[name], _target_for_band(name, "high", ranges))

    if shape_type in {"cylinder", "cone"}:
        if "wide" in tokens:
            adjusted["radius"] = _blend(adjusted["radius"], _target_for_band("radius", "high", ranges))
        if "narrow" in tokens:
            adjusted["radius"] = _blend(adjusted["radius"], _target_for_band("radius", "low", ranges))
        if "short" in tokens:
            adjusted["height"] = _blend(adjusted["height"], _target_for_band("height", "low", ranges))
            adjusted["height"] = min(adjusted["height"], adjusted["radius"] * 1.2)
        if "tall" in tokens:
            adjusted["height"] = _blend(adjusted["height"], _target_for_band("height", "high", ranges))
            adjusted["height"] = max(adjusted["height"], adjusted["radius"] * 3.0)

    elif shape_type in {"rectangular_prism", "pyramid", "wedge"}:
        footprint = max(adjusted.get("width", 0.0), adjusted.get("depth", 0.0), 1.0)
        if "wide" in tokens:
            for name in ("width", "depth"):
                if name in adjusted:
                    adjusted[name] = _blend(adjusted[name], _target_for_band(name, "high", ranges))
        if "narrow" in tokens:
            for name in ("width", "depth"):
                if name in adjusted:
                    adjusted[name] = _blend(adjusted[name], _target_for_band(name, "low", ranges))
        if "short" in tokens and "height" in adjusted:
            adjusted["height"] = _blend(adjusted["height"], _target_for_band("height", "low", ranges))
            adjusted["height"] = min(adjusted["height"], footprint * 0.75)
        if "tall" in tokens and "height" in adjusted:
            adjusted["height"] = _blend(adjusted["height"], _target_for_band("height", "high", ranges))
            adjusted["height"] = max(adjusted["height"], footprint * 1.2)

    elif shape_type == "torus":
        if "thin" in tokens:
            adjusted["inner_radius"] = _blend(adjusted["inner_radius"], _target_for_band("inner_radius", "high", ranges))
        if "thick" in tokens:
            adjusted["inner_radius"] = _blend(adjusted["inner_radius"], _target_for_band("inner_radius", "low", ranges))
        if "large" in tokens:
            adjusted["outer_radius"] = _blend(adjusted["outer_radius"], _target_for_band("outer_radius", "high", ranges))
        if "small" in tokens:
            adjusted["outer_radius"] = _blend(adjusted["outer_radius"], _target_for_band("outer_radius", "low", ranges))

    return clamp_params(shape_type, adjusted, ranges)


def build_primitive_mesh(shape_type: str, params: dict[str, float]) -> trimesh.Trimesh:
    if shape_type == "cube":
        return make_cube(width=params["width"])
    if shape_type == "rectangular_prism":
        return make_rect_prism(width=params["width"], height=params["height"], depth=params["depth"])
    if shape_type == "cylinder":
        return make_cylinder(radius=params["radius"], height=params["height"])
    if shape_type == "cone":
        return make_cone(radius=params["radius"], height=params["height"])
    if shape_type == "sphere":
        return make_sphere(radius=params["radius"])
    if shape_type == "torus":
        return make_torus(outer_radius=params["outer_radius"], inner_radius=params["inner_radius"])
    if shape_type == "pyramid":
        return make_pyramid(width=params["width"], depth=params["depth"], height=params["height"])
    if shape_type == "wedge":
        return make_wedge(width=params["width"], depth=params["depth"], height=params["height"])
    raise ValueError(f"Unsupported shape type: {shape_type}")


def rebuild_primitive_from_vector(
    shape_type: str,
    shared_param_vector: list[float],
    ranges: dict[str, tuple[float, float]] | None = None,
    prompt: str | None = None,
) -> PrimitiveBuildResult:
    params = shared_vector_to_params(shape_type, shared_param_vector)
    clamped_params = clamp_params(shape_type, params, ranges)
    if prompt:
        clamped_params = apply_prompt_semantics(shape_type, clamped_params, prompt, ranges)
    mesh = build_primitive_mesh(shape_type, clamped_params)
    return PrimitiveBuildResult(shape_type=shape_type, params=clamped_params, mesh=mesh)
