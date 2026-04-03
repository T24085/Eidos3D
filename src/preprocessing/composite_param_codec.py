"""Encode and decode composite operation parameters into fixed-length vectors."""

from __future__ import annotations

from typing import Iterable

from src.geometry.primitive_builder import clamp_params
from src.utils.constants import DEFAULT_PARAM_RANGES


COMPOSITE_PARAM_FEATURE_ORDER = [
    "width",
    "height",
    "depth",
    "radius",
    "inner_radius",
    "outer_radius",
    "sx",
    "sy",
    "sz",
    "x",
    "y",
    "z",
]

COMPOSITE_DEFAULT_FIELD_RANGES = {
    "width": DEFAULT_PARAM_RANGES["width"],
    "height": DEFAULT_PARAM_RANGES["height"],
    "depth": DEFAULT_PARAM_RANGES["depth"],
    "radius": DEFAULT_PARAM_RANGES["radius"],
    "inner_radius": DEFAULT_PARAM_RANGES["inner_radius"],
    "outer_radius": DEFAULT_PARAM_RANGES["outer_radius"],
    "sx": (0.3, 3.0),
    "sy": (0.2, 3.0),
    "sz": (0.3, 3.0),
    "x": (-40.0, 40.0),
    "y": (-10.0, 80.0),
    "z": (-40.0, 40.0),
}

OP_PARAM_FIELDS = {
    "add_cube": ["width"],
    "add_rectangular_prism": ["width", "height", "depth"],
    "add_cylinder": ["radius", "height"],
    "add_sphere": ["radius"],
    "add_pyramid": ["width", "depth", "height"],
    "add_wedge": ["width", "depth", "height"],
    "translate": [],
    "scale": ["sx", "sy", "sz"],
}

TRANSFORM_FIELDS = ["x", "y", "z"]


def active_fields_for_op(op_name: str) -> list[str]:
    fields = list(OP_PARAM_FIELDS.get(op_name, []))
    if op_name.startswith("add_") or op_name == "translate":
        fields.extend(TRANSFORM_FIELDS)
    return fields


def _read_field(operation: dict, field_name: str) -> float:
    if field_name in TRANSFORM_FIELDS:
        return float(operation.get("transform", {}).get(field_name, 0.0))
    if field_name in {"sx", "sy", "sz"}:
        return float(operation.get("params", {}).get(field_name, 1.0))
    return float(operation.get("params", {}).get(field_name, 0.0))


def build_composite_param_stats(operations_per_sample: Iterable[list[dict]], *, max_ops: int) -> dict[str, dict[str, float]]:
    values_by_field = {field_name: [] for field_name in COMPOSITE_PARAM_FEATURE_ORDER}
    for operations in operations_per_sample:
        for operation in operations[:max_ops]:
            for field_name in active_fields_for_op(operation["op"]):
                values_by_field[field_name].append(_read_field(operation, field_name))

    stats: dict[str, dict[str, float]] = {}
    for field_name in COMPOSITE_PARAM_FEATURE_ORDER:
        default_low, default_high = COMPOSITE_DEFAULT_FIELD_RANGES[field_name]
        if not values_by_field[field_name]:
            stats[field_name] = {"min": default_low, "max": default_high}
            continue
        low = min(values_by_field[field_name])
        high = max(values_by_field[field_name])
        if abs(high - low) < 1e-6:
            low = min(low - 1.0, default_low)
            high = max(high + 1.0, default_high)
        stats[field_name] = {"min": float(low), "max": float(high)}
    return stats


def normalize_field_value(field_name: str, value: float, stats: dict[str, dict[str, float]]) -> float:
    low = stats[field_name]["min"]
    high = stats[field_name]["max"]
    if abs(high - low) < 1e-6:
        return 0.0
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))


def denormalize_field_value(field_name: str, value: float, stats: dict[str, dict[str, float]]) -> float:
    low = stats[field_name]["min"]
    high = stats[field_name]["max"]
    clipped = max(0.0, min(1.0, float(value)))
    return low + clipped * (high - low)


def encode_composite_operations(
    operations: list[dict],
    *,
    max_ops: int,
    stats: dict[str, dict[str, float]] | None = None,
    normalize: bool = False,
) -> tuple[list[float], list[int]]:
    vector: list[float] = []
    mask: list[int] = []
    for slot in range(max_ops):
        operation = operations[slot] if slot < len(operations) else None
        active_fields = set(active_fields_for_op(operation["op"])) if operation else set()
        for field_name in COMPOSITE_PARAM_FEATURE_ORDER:
            active = int(field_name in active_fields)
            mask.append(active)
            if not operation or not active:
                vector.append(0.0)
                continue
            value = _read_field(operation, field_name)
            if normalize and stats is not None:
                value = normalize_field_value(field_name, value, stats)
            vector.append(float(value))
    return vector, mask


def _rounded(values: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 3) for key, value in values.items()}


def decode_composite_operations(
    op_names: list[str],
    normalized_param_vector: list[float],
    *,
    stats: dict[str, dict[str, float]],
    max_ops: int,
) -> list[dict]:
    operations: list[dict] = []
    slot_width = len(COMPOSITE_PARAM_FEATURE_ORDER)
    for slot in range(min(len(op_names), max_ops)):
        op_name = op_names[slot]
        if not op_name or op_name == "<pad>":
            continue
        offset = slot * slot_width
        slot_values = normalized_param_vector[offset : offset + slot_width]
        decoded = {
            field_name: denormalize_field_value(field_name, slot_values[index], stats)
            for index, field_name in enumerate(COMPOSITE_PARAM_FEATURE_ORDER)
        }
        if op_name.startswith("add_"):
            shape_type = op_name.replace("add_", "", 1)
            params = {
                field_name: decoded[field_name]
                for field_name in OP_PARAM_FIELDS[op_name]
            }
            params = clamp_params(shape_type, params)
            transform = {field_name: decoded[field_name] for field_name in TRANSFORM_FIELDS}
            operations.append(
                {
                    "op": op_name,
                    "params": _rounded(params),
                    "transform": _rounded(transform),
                }
            )
            continue
        if op_name == "scale":
            params = {
                field_name: max(0.2, decoded[field_name])
                for field_name in OP_PARAM_FIELDS[op_name]
            }
            operations.append(
                {
                    "op": op_name,
                    "params": _rounded(params),
                    "transform": {"x": 0.0, "y": 0.0, "z": 0.0},
                }
            )
            continue
        if op_name == "translate":
            transform = {field_name: decoded[field_name] for field_name in TRANSFORM_FIELDS}
            operations.append(
                {
                    "op": op_name,
                    "params": {},
                    "transform": _rounded(transform),
                }
            )
    return operations
