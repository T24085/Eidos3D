"""Encode family-specific composite structure targets into fixed-length vectors."""

from __future__ import annotations

from typing import Iterable


COMPOSITE_STRUCTURE_FEATURE_ORDER = [
    "bridge_clearance",
    "support_span",
    "top_span",
    "top_clearance",
    "support_mode_spheres",
    "support_mode_posts",
    "center_post_present",
    "top_is_pair",
    "top_is_centered",
    "bridge_present",
    "tiered_base_present",
]

COMPOSITE_STRUCTURE_DEFAULT_RANGES = {
    "bridge_clearance": (0.0, 20.0),
    "support_span": (0.0, 60.0),
    "top_span": (0.0, 60.0),
    "top_clearance": (0.0, 20.0),
    "support_mode_spheres": (0.0, 1.0),
    "support_mode_posts": (0.0, 1.0),
    "center_post_present": (0.0, 1.0),
    "top_is_pair": (0.0, 1.0),
    "top_is_centered": (0.0, 1.0),
    "bridge_present": (0.0, 1.0),
    "tiered_base_present": (0.0, 1.0),
}

COMPOSITE_STRUCTURE_GEOMETRIC_FEATURES = {
    "bridge_clearance",
    "support_span",
    "top_span",
    "top_clearance",
}

COMPOSITE_STRUCTURE_SEMANTIC_FEATURES = {
    feature_name for feature_name in COMPOSITE_STRUCTURE_FEATURE_ORDER if feature_name not in COMPOSITE_STRUCTURE_GEOMETRIC_FEATURES
}


def _following_scale_op(operations: list[dict], index: int) -> dict | None:
    next_index = index + 1
    if next_index >= len(operations):
        return None
    candidate = operations[next_index]
    if candidate["op"] != "scale":
        return None
    return candidate


def _transform_value(operation: dict, field_name: str, default: float = 0.0) -> float:
    return float(operation.get("transform", {}).get(field_name, default))


def _scale_value(operation: dict | None, field_name: str, default: float = 1.0) -> float:
    if not operation:
        return default
    return float(operation.get("params", {}).get(field_name, default))


def _component_half_height(operation: dict, *, scale_op: dict | None = None) -> float:
    op_name = operation["op"]
    if op_name == "add_sphere":
        return float(operation["params"]["radius"])
    if op_name in {"add_cylinder", "add_pyramid", "add_rectangular_prism", "add_wedge"}:
        return float(operation["params"]["height"]) / 2.0
    if op_name == "add_cube":
        width = float(operation["params"]["width"]) * _scale_value(scale_op, "sy")
        return width / 2.0
    return 0.0


def _component_top_y(operation: dict, *, scale_op: dict | None = None) -> float:
    return _transform_value(operation, "y") + _component_half_height(operation, scale_op=scale_op)


def _component_bottom_y(operation: dict, *, scale_op: dict | None = None) -> float:
    return _transform_value(operation, "y") - _component_half_height(operation, scale_op=scale_op)


def _support_span(left_op: dict, right_op: dict) -> float:
    return abs(_transform_value(right_op, "x") - _transform_value(left_op, "x"))


def _feature_map_for_recipe(recipe_name: str, operations: list[dict]) -> dict[str, float]:
    features: dict[str, float] = {}

    if recipe_name == "sphere_bridge" and len(operations) >= 4:
        left_sphere, right_sphere, bridge_op = operations[0], operations[1], operations[2]
        bridge_scale = _following_scale_op(operations, 2)
        support_top = max(_component_top_y(left_sphere), _component_top_y(right_sphere))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_sphere, right_sphere)
        features["support_mode_spheres"] = 1.0
        features["support_mode_posts"] = 0.0
        features["center_post_present"] = 0.0
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "arch_posts" and len(operations) >= 7:
        left_post, right_post, beam_op = operations[0], operations[3], operations[5]
        beam_scale = _following_scale_op(operations, 5)
        support_top = max(_component_top_y(left_post, scale_op=_following_scale_op(operations, 0)), _component_top_y(right_post, scale_op=_following_scale_op(operations, 3)))
        beam_bottom = _component_bottom_y(beam_op, scale_op=beam_scale)
        features["bridge_clearance"] = max(0.0, beam_bottom - support_top)
        features["support_span"] = _support_span(left_post, right_post)
        features["support_mode_spheres"] = 0.0
        features["support_mode_posts"] = 1.0
        features["center_post_present"] = 0.0
        features["top_is_pair"] = 0.0
        features["top_is_centered"] = 1.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "side_spheres_bar" and len(operations) >= 4:
        bar_op, left_sphere, right_sphere, post_op = operations[0], operations[1], operations[2], operations[3]
        features["top_span"] = _support_span(left_sphere, right_sphere)
        features["top_clearance"] = max(0.0, _component_bottom_y(bar_op) - _component_top_y(post_op))
        features["support_mode_spheres"] = 0.0
        features["support_mode_posts"] = 0.0
        features["center_post_present"] = 1.0
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "pyramid_platform" and len(operations) >= 2:
        base_op, pyramid_op = operations[0], operations[1]
        features["top_span"] = 0.0
        features["top_clearance"] = max(0.0, _component_bottom_y(pyramid_op) - _component_top_y(base_op))
        features["top_is_pair"] = 0.0
        features["top_is_centered"] = 1.0
        features["bridge_present"] = 0.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "stepped_pyramid" and len(operations) >= 4:
        top_platform, pyramid_op = operations[2], operations[3]
        features["top_span"] = 0.0
        features["top_clearance"] = max(0.0, _component_bottom_y(pyramid_op) - _component_top_y(top_platform))
        features["top_is_pair"] = 0.0
        features["top_is_centered"] = 1.0
        features["bridge_present"] = 0.0
        features["tiered_base_present"] = 1.0

    elif recipe_name == "stepped_pyramid_pair" and len(operations) >= 5:
        top_platform, left_pyramid, right_pyramid = operations[2], operations[3], operations[4]
        features["top_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_clearance"] = max(
            0.0,
            min(_component_bottom_y(left_pyramid), _component_bottom_y(right_pyramid)) - _component_top_y(top_platform),
        )
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 0.0
        features["tiered_base_present"] = 1.0

    elif recipe_name == "pyramid_pair" and len(operations) >= 3:
        base_op, left_pyramid, right_pyramid = operations[0], operations[1], operations[2]
        features["top_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_clearance"] = max(
            0.0,
            min(_component_bottom_y(left_pyramid), _component_bottom_y(right_pyramid)) - _component_top_y(base_op),
        )
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 0.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "cylinder_bridge" and len(operations) >= 4:
        left_cylinder, right_cylinder, bridge_op = operations[0], operations[1], operations[2]
        bridge_scale = _following_scale_op(operations, 2)
        support_top = max(_component_top_y(left_cylinder), _component_top_y(right_cylinder))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_cylinder, right_cylinder)
        features["support_mode_spheres"] = 0.0
        features["support_mode_posts"] = 1.0
        features["center_post_present"] = 0.0
        features["top_is_pair"] = 0.0
        features["top_is_centered"] = 1.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "pyramid_bridge" and len(operations) >= 5:
        base_op, left_pyramid, right_pyramid, bridge_op = operations[0], operations[1], operations[2], operations[3]
        bridge_scale = _following_scale_op(operations, 3)
        support_top = max(_component_top_y(left_pyramid), _component_top_y(right_pyramid))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_clearance"] = max(
            0.0,
            min(_component_bottom_y(left_pyramid), _component_bottom_y(right_pyramid)) - _component_top_y(base_op),
        )
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "tower_bridge" and len(operations) >= 7:
        left_cylinder, right_cylinder = operations[1], operations[2]
        left_sphere, right_sphere, bridge_op = operations[3], operations[4], operations[5]
        bridge_scale = _following_scale_op(operations, 5)
        support_top = max(_component_top_y(left_sphere), _component_top_y(right_sphere))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_cylinder, right_cylinder)
        features["top_span"] = _support_span(left_sphere, right_sphere)
        features["support_mode_spheres"] = 0.0
        features["support_mode_posts"] = 1.0
        features["center_post_present"] = 0.0
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "capped_arch_posts" and len(operations) >= 6:
        left_post, right_post, left_cap, right_cap, bridge_op = operations[0], operations[1], operations[2], operations[3], operations[4]
        bridge_scale = _following_scale_op(operations, 4)
        support_top = max(_component_top_y(left_cap), _component_top_y(right_cap))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_post, right_post)
        features["top_span"] = _support_span(left_cap, right_cap)
        features["support_mode_spheres"] = 0.0
        features["support_mode_posts"] = 1.0
        features["center_post_present"] = 0.0
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 0.0

    elif recipe_name == "stepped_pyramid_bridge" and len(operations) >= 7:
        top_platform = operations[2]
        left_pyramid, right_pyramid, bridge_op = operations[3], operations[4], operations[5]
        bridge_scale = _following_scale_op(operations, 5)
        support_top = max(_component_top_y(left_pyramid), _component_top_y(right_pyramid))
        bridge_bottom = _component_bottom_y(bridge_op, scale_op=bridge_scale)
        features["bridge_clearance"] = max(0.0, bridge_bottom - support_top)
        features["support_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_span"] = _support_span(left_pyramid, right_pyramid)
        features["top_clearance"] = max(
            0.0,
            min(_component_bottom_y(left_pyramid), _component_bottom_y(right_pyramid)) - _component_top_y(top_platform),
        )
        features["top_is_pair"] = 1.0
        features["top_is_centered"] = 0.0
        features["bridge_present"] = 1.0
        features["tiered_base_present"] = 1.0

    return features


def build_composite_structure_stats(
    recipe_names: Iterable[str],
    operations_per_sample: Iterable[list[dict]],
) -> dict[str, dict[str, float]]:
    values_by_feature = {feature_name: [] for feature_name in COMPOSITE_STRUCTURE_FEATURE_ORDER}
    for recipe_name, operations in zip(recipe_names, operations_per_sample, strict=True):
        feature_map = _feature_map_for_recipe(recipe_name, operations)
        for feature_name, value in feature_map.items():
            values_by_feature[feature_name].append(float(value))

    stats: dict[str, dict[str, float]] = {}
    for feature_name in COMPOSITE_STRUCTURE_FEATURE_ORDER:
        default_low, default_high = COMPOSITE_STRUCTURE_DEFAULT_RANGES[feature_name]
        if not values_by_feature[feature_name]:
            stats[feature_name] = {"min": default_low, "max": default_high}
            continue
        low = min(values_by_feature[feature_name])
        high = max(values_by_feature[feature_name])
        if abs(high - low) < 1e-6:
            low = min(default_low, low - 1.0)
            high = max(default_high, high + 1.0)
        stats[feature_name] = {"min": float(low), "max": float(high)}
    return stats


def normalize_structure_value(feature_name: str, value: float, stats: dict[str, dict[str, float]]) -> float:
    low = float(stats[feature_name]["min"])
    high = float(stats[feature_name]["max"])
    if abs(high - low) < 1e-6:
        return 0.0
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))


def denormalize_structure_value(feature_name: str, value: float, stats: dict[str, dict[str, float]]) -> float:
    low = float(stats[feature_name]["min"])
    high = float(stats[feature_name]["max"])
    clipped = max(0.0, min(1.0, float(value)))
    return low + clipped * (high - low)


def encode_composite_structure_targets(
    recipe_name: str,
    operations: list[dict],
    *,
    stats: dict[str, dict[str, float]] | None = None,
    normalize: bool = False,
) -> tuple[list[float], list[int]]:
    feature_map = _feature_map_for_recipe(recipe_name, operations)
    vector: list[float] = []
    mask: list[int] = []
    for feature_name in COMPOSITE_STRUCTURE_FEATURE_ORDER:
        if feature_name not in feature_map:
            vector.append(0.0)
            mask.append(0)
            continue
        value = float(feature_map[feature_name])
        if normalize and stats is not None:
            value = normalize_structure_value(feature_name, value, stats)
        vector.append(value)
        mask.append(1)
    return vector, mask


def decode_composite_structure_targets(
    normalized_vector: list[float],
    mask: list[int] | None,
    *,
    stats: dict[str, dict[str, float]],
) -> dict[str, float]:
    decoded: dict[str, float] = {}
    for index, feature_name in enumerate(COMPOSITE_STRUCTURE_FEATURE_ORDER):
        if mask is not None and (index >= len(mask) or not mask[index]):
            continue
        if index >= len(normalized_vector):
            break
        decoded[feature_name] = round(
            denormalize_structure_value(feature_name, normalized_vector[index], stats),
            4,
        )
    return decoded
