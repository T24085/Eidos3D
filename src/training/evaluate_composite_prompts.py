"""Evaluate composite prompt inference against recipe and structure expectations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.geometry.composite_builder import build_composite_components
from src.inference.composite_pipeline import load_composite_inference_bundle, predict_composite_prompt_result
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory
from src.utils.logging_utils import configure_logging


def _component_summary(component: dict) -> dict:
    mesh = component["mesh"]
    centroid = mesh.centroid.tolist()
    extents = mesh.bounding_box.extents.tolist()
    bounds = mesh.bounds.tolist()
    return {
        "op": component["op"],
        "centroid": [round(float(value), 4) for value in centroid],
        "extents": [round(float(value), 4) for value in extents],
        "bounds": [[round(float(value), 4) for value in row] for row in bounds],
    }


def _top_y(summary: dict) -> float:
    return float(summary["centroid"][1]) + (float(summary["extents"][1]) / 2.0)


def _bottom_y(summary: dict) -> float:
    return float(summary["centroid"][1]) - (float(summary["extents"][1]) / 2.0)


def _sequence_signature_matches(recipe_name: str, expected_ops: list[str], selected_ops: list[str]) -> bool:
    if selected_ops == expected_ops:
        return True
    if recipe_name == "side_spheres_bar":
        valid_signatures = {
            tuple(expected_ops),
            ("add_rectangular_prism", "add_sphere", "add_sphere", "add_rectangular_prism"),
            ("add_rectangular_prism", "add_sphere", "add_sphere", "add_cube", "scale"),
        }
        return tuple(selected_ops) in valid_signatures
    return False


def _check_stacked_tower(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) < 3:
        return False, ["expected at least 3 additive components"]
    base, pillar, top = summaries[0], summaries[1], summaries[2]
    checks = [
        pillar["op"] == "add_cylinder",
        top["op"] == "add_sphere",
        pillar["centroid"][1] > base["centroid"][1],
        top["centroid"][1] > pillar["centroid"][1],
        abs(pillar["centroid"][0] - base["centroid"][0]) <= base["extents"][0] * 0.2,
        abs(top["centroid"][0] - pillar["centroid"][0]) <= max(top["extents"][0], pillar["extents"][0]) * 0.25,
        pillar["extents"][1] > pillar["extents"][0],
    ]
    reasons = []
    if not checks[0]:
        reasons.append("middle component is not a cylinder")
    if not checks[1]:
        reasons.append("top component is not a sphere")
    if not checks[2]:
        reasons.append("pillar is not above base")
    if not checks[3]:
        reasons.append("sphere is not above pillar")
    if not checks[4]:
        reasons.append("pillar is not centered on base")
    if not checks[5]:
        reasons.append("sphere is not centered on pillar")
    if not checks[6]:
        reasons.append("pillar is not vertically oriented")
    return all(checks), reasons


def _check_dual_cylinders(summaries: list[dict]) -> tuple[bool, list[str]]:
    cylinders = [summary for summary in summaries if summary["op"] == "add_cylinder"]
    if len(cylinders) != 2:
        return False, ["expected two cylinders"]
    checks = [
        cylinders[0]["centroid"][1] > summaries[0]["centroid"][1],
        cylinders[1]["centroid"][1] > summaries[0]["centroid"][1],
        cylinders[0]["centroid"][0] * cylinders[1]["centroid"][0] < 0,
        abs(cylinders[0]["centroid"][1] - cylinders[1]["centroid"][1]) <= 2.0,
    ]
    reasons = []
    if not checks[0] or not checks[1]:
        reasons.append("cylinders are not above the base")
    if not checks[2]:
        reasons.append("cylinders are not placed on opposite sides")
    if not checks[3]:
        reasons.append("cylinders are not at matching heights")
    return all(checks), reasons


def _check_sphere_on_base(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 2:
        return False, ["expected base plus sphere"]
    base, sphere = summaries
    checks = [
        sphere["op"] == "add_sphere",
        sphere["centroid"][1] > base["centroid"][1],
        sphere["bounds"][0][1] >= base["bounds"][1][1] - 1.0,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("top component is not a sphere")
    if not checks[1]:
        reasons.append("sphere is not above the base")
    if not checks[2]:
        reasons.append("sphere does not sit on the base")
    return all(checks), reasons


def _check_dual_spheres_base(summaries: list[dict]) -> tuple[bool, list[str]]:
    spheres = [summary for summary in summaries if summary["op"] == "add_sphere"]
    base = next((summary for summary in summaries if summary["op"] == "add_rectangular_prism"), None)
    if len(spheres) != 2 or base is None:
        return False, ["expected base plus two spheres"]
    checks = [
        spheres[0]["centroid"][1] > base["centroid"][1],
        spheres[1]["centroid"][1] > base["centroid"][1],
        spheres[0]["centroid"][0] * spheres[1]["centroid"][0] < 0,
        abs(spheres[0]["centroid"][1] - spheres[1]["centroid"][1]) <= 2.0,
    ]
    reasons = []
    if not checks[0] or not checks[1]:
        reasons.append("spheres are not above the base")
    if not checks[2]:
        reasons.append("spheres are not placed on opposite sides")
    if not checks[3]:
        reasons.append("spheres are not aligned at matching heights")
    return all(checks), reasons


def _check_offset_blocks(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 2:
        return False, ["expected two blocks"]
    lower, upper = summaries
    checks = [
        upper["centroid"][1] > lower["centroid"][1],
        abs(upper["centroid"][0] - lower["centroid"][0]) >= lower["extents"][0] * 0.15,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("upper block is not above lower block")
    if not checks[1]:
        reasons.append("upper block is not horizontally offset")
    return all(checks), reasons


def _check_sphere_bridge(summaries: list[dict]) -> tuple[bool, list[str]]:
    spheres = [summary for summary in summaries if summary["op"] == "add_sphere"]
    bars = [summary for summary in summaries if summary["op"] == "add_cube"]
    if len(spheres) != 2 or len(bars) != 1:
        return False, ["expected two spheres and one bridge block"]
    bridge = bars[0]
    bridge_clearance = _bottom_y(bridge) - max(_top_y(sphere) for sphere in spheres)
    checks = [
        bridge_clearance >= max(max(float(sphere["extents"][1]) for sphere in spheres) * 0.06, 0.35),
        spheres[0]["centroid"][0] * spheres[1]["centroid"][0] < 0,
        abs(float(spheres[0]["centroid"][1]) - float(spheres[1]["centroid"][1])) <= 1.5,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("bridge does not clear the spheres")
    if not checks[1]:
        reasons.append("spheres are not placed on opposite sides")
    if not checks[2]:
        reasons.append("support spheres are not level with each other")
    return all(checks), reasons


def _check_arch_posts(summaries: list[dict]) -> tuple[bool, list[str]]:
    posts = [summary for summary in summaries if summary["op"] == "add_cube"][:2]
    beam = summaries[-1]
    if len(posts) != 2:
        return False, ["expected two posts"]
    checks = [
        beam["centroid"][1] > max(post["centroid"][1] for post in posts),
        posts[0]["centroid"][0] * posts[1]["centroid"][0] < 0,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("beam is not above the posts")
    if not checks[1]:
        reasons.append("posts are not placed on opposite sides")
    return all(checks), reasons


def _check_ramp_tower(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 3:
        return False, ["expected wedge, cylinder, and sphere"]
    wedge, pillar, top = summaries
    checks = [
        wedge["op"] == "add_wedge",
        pillar["op"] == "add_cylinder",
        top["op"] == "add_sphere",
        pillar["centroid"][1] > wedge["centroid"][1],
        top["centroid"][1] > pillar["centroid"][1],
        pillar["extents"][1] > pillar["extents"][0],
    ]
    reasons = []
    if not checks[0]:
        reasons.append("base is not a wedge")
    if not checks[1]:
        reasons.append("middle component is not a cylinder")
    if not checks[2]:
        reasons.append("top component is not a sphere")
    if not checks[3]:
        reasons.append("pillar is not above wedge")
    if not checks[4]:
        reasons.append("sphere is not above pillar")
    if not checks[5]:
        reasons.append("pillar is not vertically oriented")
    return all(checks), reasons


def _check_pyramid_platform(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 2:
        return False, ["expected platform plus pyramid"]
    base, pyramid = summaries
    checks = [
        pyramid["op"] == "add_pyramid",
        pyramid["centroid"][1] > base["centroid"][1],
    ]
    reasons = []
    if not checks[0]:
        reasons.append("top component is not a pyramid")
    if not checks[1]:
        reasons.append("pyramid is not above the platform")
    return all(checks), reasons


def _check_side_spheres_bar(summaries: list[dict]) -> tuple[bool, list[str]]:
    spheres = [summary for summary in summaries if summary["op"] == "add_sphere"]
    supports = [summary for summary in summaries if summary["op"] in {"add_rectangular_prism", "add_cube"}]
    if len(spheres) != 2 or len(supports) != 2:
        return False, ["expected one bar, one center support, and two side spheres"]
    bar = max(supports, key=lambda summary: float(summary["extents"][0]))
    post = max((summary for summary in supports if summary is not bar), key=lambda summary: float(summary["extents"][1]))
    checks = [
        spheres[0]["centroid"][0] * spheres[1]["centroid"][0] < 0,
        abs(spheres[0]["centroid"][1] - bar["centroid"][1]) <= 2.0,
        abs(spheres[1]["centroid"][1] - bar["centroid"][1]) <= 2.0,
        abs(float(post["centroid"][0]) - float(bar["centroid"][0])) <= max(float(post["extents"][0]), 1.5),
        _top_y(post) >= _bottom_y(bar) - max(float(bar["extents"][1]) * 0.55, 0.9),
        float(post["extents"][1]) > float(bar["extents"][1]) * 1.6,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("side spheres are not placed on opposite sides")
    if not checks[1] or not checks[2]:
        reasons.append("side spheres are not aligned with the bar")
    if not checks[3]:
        reasons.append("center support is not aligned beneath the bar")
    if not checks[4]:
        reasons.append("center support does not reach the bar")
    if not checks[5]:
        reasons.append("center support is not distinct from the horizontal bar")
    return all(checks), reasons


def _check_stepped_platform(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 3:
        return False, ["expected three platform levels"]
    checks = [
        summaries[1]["centroid"][1] > summaries[0]["centroid"][1],
        summaries[2]["centroid"][1] > summaries[1]["centroid"][1],
    ]
    reasons = []
    if not checks[0]:
        reasons.append("second level is not above first level")
    if not checks[1]:
        reasons.append("third level is not above second level")
    return all(checks), reasons


def _check_stepped_pyramid(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 4:
        return False, ["expected three platforms and one pyramid"]
    base1, base2, base3, pyramid = summaries
    checks = [
        base1["op"] == "add_rectangular_prism",
        base2["op"] == "add_rectangular_prism",
        base3["op"] == "add_rectangular_prism",
        pyramid["op"] == "add_pyramid",
        base2["centroid"][1] > base1["centroid"][1],
        base3["centroid"][1] > base2["centroid"][1],
        pyramid["centroid"][1] > base3["centroid"][1],
    ]
    reasons = []
    if not checks[0] or not checks[1] or not checks[2]:
        reasons.append("expected three stacked rectangular platforms")
    if not checks[3]:
        reasons.append("top component is not a pyramid")
    if not checks[4]:
        reasons.append("second platform is not above first")
    if not checks[5]:
        reasons.append("third platform is not above second")
    if not checks[6]:
        reasons.append("pyramid is not above stepped base")
    return all(checks), reasons


def _check_stepped_pyramid_pair(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 5:
        return False, ["expected three platforms and two pyramids"]
    base1, base2, base3, pyramid1, pyramid2 = summaries
    checks = [
        base1["op"] == "add_rectangular_prism",
        base2["op"] == "add_rectangular_prism",
        base3["op"] == "add_rectangular_prism",
        pyramid1["op"] == "add_pyramid",
        pyramid2["op"] == "add_pyramid",
        base2["centroid"][1] > base1["centroid"][1],
        base3["centroid"][1] > base2["centroid"][1],
        pyramid1["centroid"][1] > base3["centroid"][1],
        pyramid2["centroid"][1] > base3["centroid"][1],
        pyramid1["centroid"][0] * pyramid2["centroid"][0] < 0,
    ]
    reasons = []
    if not checks[0] or not checks[1] or not checks[2]:
        reasons.append("expected three stacked rectangular platforms")
    if not checks[3] or not checks[4]:
        reasons.append("top components are not two pyramids")
    if not checks[5]:
        reasons.append("second platform is not above first")
    if not checks[6]:
        reasons.append("third platform is not above second")
    if not checks[7] or not checks[8]:
        reasons.append("pyramids are not above stepped base")
    if not checks[9]:
        reasons.append("pyramids are not placed on opposite sides")
    return all(checks), reasons


def _check_pyramid_pair(summaries: list[dict]) -> tuple[bool, list[str]]:
    pyramids = [summary for summary in summaries if summary["op"] == "add_pyramid"]
    base = next((summary for summary in summaries if summary["op"] == "add_rectangular_prism"), None)
    if len(pyramids) != 2 or base is None:
        return False, ["expected base plus two pyramids"]
    checks = [
        pyramids[0]["centroid"][1] > base["centroid"][1],
        pyramids[1]["centroid"][1] > base["centroid"][1],
        pyramids[0]["centroid"][0] * pyramids[1]["centroid"][0] < 0,
    ]
    reasons = []
    if not checks[0] or not checks[1]:
        reasons.append("pyramids are not above the base")
    if not checks[2]:
        reasons.append("pyramids are not placed on opposite sides")
    return all(checks), reasons


def _check_cylinder_bridge(summaries: list[dict]) -> tuple[bool, list[str]]:
    cylinders = [summary for summary in summaries if summary["op"] == "add_cylinder"]
    bars = [summary for summary in summaries if summary["op"] == "add_cube"]
    if len(cylinders) != 2 or len(bars) != 1:
        return False, ["expected two cylinders and one top beam"]
    bridge = bars[0]
    checks = [
        bridge["centroid"][1] > max(cylinder["centroid"][1] for cylinder in cylinders),
        cylinders[0]["centroid"][0] * cylinders[1]["centroid"][0] < 0,
        abs(cylinders[0]["centroid"][1] - cylinders[1]["centroid"][1]) <= 2.0,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("beam is not above the cylinders")
    if not checks[1]:
        reasons.append("cylinders are not placed on opposite sides")
    if not checks[2]:
        reasons.append("cylinders are not at matching heights")
    return all(checks), reasons


def _check_pyramid_tower(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 3:
        return False, ["expected base, pyramid, and sphere"]
    base, pyramid, top = summaries
    checks = [
        base["op"] == "add_rectangular_prism",
        pyramid["op"] == "add_pyramid",
        top["op"] == "add_sphere",
        pyramid["centroid"][1] > base["centroid"][1],
        top["centroid"][1] > pyramid["centroid"][1],
    ]
    reasons = []
    if not checks[0]:
        reasons.append("base is not a rectangular prism")
    if not checks[1]:
        reasons.append("middle component is not a pyramid")
    if not checks[2]:
        reasons.append("top component is not a sphere")
    if not checks[3]:
        reasons.append("pyramid is not above the base")
    if not checks[4]:
        reasons.append("sphere is not above the pyramid")
    return all(checks), reasons


def _check_stepped_tower(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 5:
        return False, ["expected three platforms, cylinder, and sphere"]
    base1, base2, base3, pillar, top = summaries
    checks = [
        base1["op"] == "add_rectangular_prism",
        base2["op"] == "add_rectangular_prism",
        base3["op"] == "add_rectangular_prism",
        pillar["op"] == "add_cylinder",
        top["op"] == "add_sphere",
        base2["centroid"][1] > base1["centroid"][1],
        base3["centroid"][1] > base2["centroid"][1],
        pillar["centroid"][1] > base3["centroid"][1],
        top["centroid"][1] > pillar["centroid"][1],
    ]
    reasons = []
    if not checks[0] or not checks[1] or not checks[2]:
        reasons.append("expected three stacked rectangular platforms")
    if not checks[3]:
        reasons.append("pillar is not a cylinder")
    if not checks[4]:
        reasons.append("top component is not a sphere")
    if not checks[5]:
        reasons.append("second platform is not above first")
    if not checks[6]:
        reasons.append("third platform is not above second")
    if not checks[7]:
        reasons.append("cylinder is not above stepped base")
    if not checks[8]:
        reasons.append("sphere is not above cylinder")
    return all(checks), reasons


def _check_pyramid_bridge(summaries: list[dict]) -> tuple[bool, list[str]]:
    pyramids = [summary for summary in summaries if summary["op"] == "add_pyramid"]
    beams = [summary for summary in summaries if summary["op"] == "add_cube"]
    base = next((summary for summary in summaries if summary["op"] == "add_rectangular_prism"), None)
    if len(pyramids) != 2 or len(beams) != 1 or base is None:
        return False, ["expected base, two pyramids, and one top beam"]
    beam = beams[0]
    checks = [
        pyramids[0]["centroid"][1] > base["centroid"][1],
        pyramids[1]["centroid"][1] > base["centroid"][1],
        pyramids[0]["centroid"][0] * pyramids[1]["centroid"][0] < 0,
        beam["centroid"][1] > max(pyramid["centroid"][1] for pyramid in pyramids),
    ]
    reasons = []
    if not checks[0] or not checks[1]:
        reasons.append("pyramids are not above the base")
    if not checks[2]:
        reasons.append("pyramids are not placed on opposite sides")
    if not checks[3]:
        reasons.append("beam is not above the pyramids")
    return all(checks), reasons


def _check_tower_bridge(summaries: list[dict]) -> tuple[bool, list[str]]:
    cylinders = [summary for summary in summaries if summary["op"] == "add_cylinder"]
    spheres = [summary for summary in summaries if summary["op"] == "add_sphere"]
    beams = [summary for summary in summaries if summary["op"] == "add_cube"]
    base = next((summary for summary in summaries if summary["op"] == "add_rectangular_prism"), None)
    if len(cylinders) != 2 or len(spheres) != 2 or len(beams) != 1 or base is None:
        return False, ["expected base, two cylinders, two spheres, and one top beam"]
    beam = beams[0]
    beam_clearance = _bottom_y(beam) - max(_top_y(sphere) for sphere in spheres)
    checks = [
        cylinders[0]["centroid"][1] > base["centroid"][1],
        cylinders[1]["centroid"][1] > base["centroid"][1],
        cylinders[0]["centroid"][0] * cylinders[1]["centroid"][0] < 0,
        spheres[0]["centroid"][1] > cylinders[0]["centroid"][1],
        spheres[1]["centroid"][1] > cylinders[1]["centroid"][1],
        beam_clearance >= max(max(float(sphere["extents"][1]) for sphere in spheres) * 0.1, 0.45),
        float(base["extents"][0]) > abs(float(cylinders[0]["centroid"][0]) - float(cylinders[1]["centroid"][0])) + (max(float(cylinders[0]["extents"][0]), float(cylinders[1]["extents"][0])) * 0.5),
    ]
    reasons = []
    if not checks[0] or not checks[1]:
        reasons.append("cylinders are not above the base")
    if not checks[2]:
        reasons.append("cylinders are not placed on opposite sides")
    if not checks[3] or not checks[4]:
        reasons.append("spheres are not above the cylinders")
    if not checks[5]:
        reasons.append("beam does not clear the sphere-capped towers")
    if not checks[6]:
        reasons.append("base is not wide enough for the paired towers")
    return all(checks), reasons


def _check_capped_arch_posts(summaries: list[dict]) -> tuple[bool, list[str]]:
    posts = [summary for summary in summaries if summary["op"] == "add_rectangular_prism"]
    spheres = [summary for summary in summaries if summary["op"] == "add_sphere"]
    beams = [summary for summary in summaries if summary["op"] == "add_cube"]
    if len(posts) != 2 or len(spheres) != 2 or len(beams) != 1:
        return False, ["expected two rectangular posts, two caps, and one top beam"]
    beam = beams[0]
    beam_clearance = _bottom_y(beam) - max(_top_y(sphere) for sphere in spheres)
    checks = [
        posts[0]["centroid"][0] * posts[1]["centroid"][0] < 0,
        spheres[0]["centroid"][1] > posts[0]["centroid"][1],
        spheres[1]["centroid"][1] > posts[1]["centroid"][1],
        beam_clearance >= 0.15,
        beam_clearance <= max(max(float(sphere["extents"][1]) for sphere in spheres) * 1.1, 4.0),
        float(posts[0]["extents"][1]) > float(posts[0]["extents"][0]) * 1.25,
        float(posts[1]["extents"][1]) > float(posts[1]["extents"][0]) * 1.25,
    ]
    reasons = []
    if not checks[0]:
        reasons.append("posts are not on opposite sides")
    if not checks[1] or not checks[2]:
        reasons.append("caps are not above the posts")
    if not checks[3]:
        reasons.append("beam is too low over the capped posts")
    if not checks[4]:
        reasons.append("beam sits too high above the capped posts")
    if not checks[5] or not checks[6]:
        reasons.append("posts are not tall rectangular supports")
    return all(checks), reasons


def _check_stepped_pyramid_bridge(summaries: list[dict]) -> tuple[bool, list[str]]:
    if len(summaries) != 6:
        return False, ["expected three platforms, two pyramids, and one bridge beam"]
    base1, base2, base3, pyramid1, pyramid2, beam = summaries
    checks = [
        base1["op"] == "add_rectangular_prism",
        base2["op"] == "add_rectangular_prism",
        base3["op"] == "add_rectangular_prism",
        pyramid1["op"] == "add_pyramid",
        pyramid2["op"] == "add_pyramid",
        beam["op"] == "add_cube",
        base2["centroid"][1] > base1["centroid"][1],
        base3["centroid"][1] > base2["centroid"][1],
        pyramid1["centroid"][1] > base3["centroid"][1],
        pyramid2["centroid"][1] > base3["centroid"][1],
        pyramid1["centroid"][0] * pyramid2["centroid"][0] < 0,
        beam["centroid"][1] > max(pyramid1["centroid"][1], pyramid2["centroid"][1]),
    ]
    reasons = []
    if not checks[0] or not checks[1] or not checks[2]:
        reasons.append("expected three stacked rectangular platforms")
    if not checks[3] or not checks[4]:
        reasons.append("top components are not two pyramids")
    if not checks[5]:
        reasons.append("top bridge is not a cube beam")
    if not checks[6]:
        reasons.append("second platform is not above first")
    if not checks[7]:
        reasons.append("third platform is not above second")
    if not checks[8] or not checks[9]:
        reasons.append("pyramids are not above stepped base")
    if not checks[10]:
        reasons.append("pyramids are not placed on opposite sides")
    if not checks[11]:
        reasons.append("beam is not above the pyramids")
    return all(checks), reasons


STRUCTURE_CHECKS = {
    "stacked_tower": _check_stacked_tower,
    "dual_cylinders": _check_dual_cylinders,
    "sphere_on_base": _check_sphere_on_base,
    "dual_spheres_base": _check_dual_spheres_base,
    "offset_blocks": _check_offset_blocks,
    "sphere_bridge": _check_sphere_bridge,
    "arch_posts": _check_arch_posts,
    "ramp_tower": _check_ramp_tower,
    "pyramid_platform": _check_pyramid_platform,
    "side_spheres_bar": _check_side_spheres_bar,
    "stepped_platform": _check_stepped_platform,
    "stepped_pyramid": _check_stepped_pyramid,
    "stepped_pyramid_pair": _check_stepped_pyramid_pair,
    "pyramid_pair": _check_pyramid_pair,
    "cylinder_bridge": _check_cylinder_bridge,
    "pyramid_tower": _check_pyramid_tower,
    "stepped_tower": _check_stepped_tower,
    "pyramid_bridge": _check_pyramid_bridge,
    "tower_bridge": _check_tower_bridge,
    "capped_arch_posts": _check_capped_arch_posts,
    "stepped_pyramid_bridge": _check_stepped_pyramid_bridge,
}


def _canonical_examples(examples: list[dict]) -> list[dict]:
    by_prompt: dict[str, dict] = {}
    for example in examples:
        by_prompt.setdefault(example["prompt"], example)
    return [by_prompt[prompt] for prompt in sorted(by_prompt)]


def _evaluate_example(bundle, example: dict) -> dict:
    result = predict_composite_prompt_result(bundle, example["prompt"])
    prediction = result.prediction
    expected_ops = [operation["op"] for operation in example["operations"]]
    selected_ops = [operation["op"] for operation in result.operations]
    sequence_exact_match = _sequence_signature_matches(example["recipe_name"], expected_ops, selected_ops)
    components = build_composite_components(result.operations)
    summaries = [_component_summary(component) for component in components]
    structure_ok, structure_reasons = STRUCTURE_CHECKS[prediction.template_recipe_name](summaries)
    return {
        "prompt": example["prompt"],
        "expected_recipe": example["recipe_name"],
        "predicted_recipe": prediction.template_recipe_name,
        "recipe_match": prediction.template_recipe_name == example["recipe_name"],
        "expected_ops": expected_ops,
        "predicted_ops": prediction.predicted_ops,
        "selected_ops": selected_ops,
        "sequence_exact_match": sequence_exact_match,
        "structure_passed": structure_ok,
        "structure_reasons": structure_reasons,
        "selected_template_id": prediction.template_sample_id,
        "reconstruction_mode": prediction.reconstruction_mode,
        "used_template_fallback": prediction.used_template_fallback,
        "component_summaries": summaries,
        "valid_mesh": prediction.valid_mesh,
        "passed": (
            prediction.valid_mesh
            and prediction.template_recipe_name == example["recipe_name"]
            and sequence_exact_match
            and structure_ok
        ),
    }


def _build_markdown_report(report: dict) -> str:
    lines = [
        "# Composite Prompt Evaluation",
        "",
        f"- Cases: {report['summary']['total_cases']}",
        f"- Passed: {report['summary']['passed_cases']}",
        f"- Pass rate: {report['summary']['pass_rate']:.3f}",
        f"- Recipe match rate: {report['summary']['recipe_match_rate']:.3f}",
        f"- Exact sequence rate: {report['summary']['sequence_exact_rate']:.3f}",
        f"- Structure pass rate: {report['summary']['structure_pass_rate']:.3f}",
        "",
    ]
    for case in report["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        lines.append(f"## {case['prompt']} - {status}")
        lines.append("")
        lines.append(f"- Expected recipe: `{case['expected_recipe']}`")
        lines.append(f"- Predicted recipe: `{case['predicted_recipe']}`")
        lines.append(f"- Recipe match: `{case['recipe_match']}`")
        lines.append(f"- Exact op sequence match: `{case['sequence_exact_match']}`")
        lines.append(f"- Structure passed: `{case['structure_passed']}`")
        if case["structure_reasons"]:
            lines.append(f"- Structure notes: `{'; '.join(case['structure_reasons'])}`")
        lines.append(f"- Expected ops: `{case['expected_ops']}`")
        lines.append(f"- Selected ops: `{case['selected_ops']}`")
        lines.append("")
    return "\n".join(lines)


def evaluate_composite_prompts(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_json_path: str | Path = "outputs/eval/composite_prompt_report.json",
) -> dict:
    logger = configure_logging("outputs/logs/evaluate_composite_prompts.log")
    bundle = load_composite_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )
    cases = [_evaluate_example(bundle, example) for example in _canonical_examples(bundle.examples)]
    total_cases = len(cases)
    passed_cases = sum(1 for case in cases if case["passed"])
    recipe_matches = sum(1 for case in cases if case["recipe_match"])
    exact_matches = sum(1 for case in cases if case["sequence_exact_match"])
    structure_matches = sum(1 for case in cases if case["structure_passed"])
    report = {
        "summary": {
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "pass_rate": passed_cases / max(total_cases, 1),
            "recipe_match_rate": recipe_matches / max(total_cases, 1),
            "sequence_exact_rate": exact_matches / max(total_cases, 1),
            "structure_pass_rate": structure_matches / max(total_cases, 1),
        },
        "cases": cases,
    }
    output_json = Path(output_json_path)
    ensure_directory(output_json.parent)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_json.with_suffix(".md").write_text(_build_markdown_report(report), encoding="utf-8")
    logger.info("Saved composite prompt report to %s", output_json)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate composite prompt inference")
    parser.add_argument("--config", default="configs/composite_config.yaml")
    parser.add_argument("--output-json", default="outputs/eval/composite_prompt_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    evaluate_composite_prompts(
        checkpoint_path=config.get("checkpoint_path", "outputs/models/composite_model.pt"),
        dataset_artifact_path=config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        output_json_path=args.output_json,
    )


if __name__ == "__main__":
    main()
