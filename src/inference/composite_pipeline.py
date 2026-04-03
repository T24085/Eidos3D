"""Inference helpers for composite prompt-to-operation generation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import re
from datetime import datetime
from pathlib import Path

import torch
import trimesh

from src.data_generation.preview_renderer import render_mesh_preview
from src.geometry.composite_builder import build_composite_mesh
from src.geometry.mesh_validator import validate_mesh
from src.geometry.stl_exporter import export_mesh_to_stl
from src.models.composite_sequence_net import CompositeSequenceNet
from src.preprocessing.composite_param_codec import decode_composite_operations
from src.preprocessing.text_encoder import VocabularyEncoder
from src.schemas.prediction_schema import CompositePrediction
from src.utils.file_utils import ensure_directory, write_json


@dataclass
class CompositeInferenceBundle:
    model: CompositeSequenceNet
    encoder: VocabularyEncoder
    op_id_to_name: dict[int, str]
    max_prompt_length: int
    max_ops: int
    examples: list[dict]
    heldout_examples: list[dict]
    composite_param_feature_order: list[str] | None
    composite_param_stats: dict[str, dict[str, float]] | None


@dataclass
class CompositePredictionResult:
    prediction: CompositePrediction
    operations: list[dict]
    mesh: trimesh.Trimesh


STOPWORDS = {
    "a",
    "an",
    "and",
    "with",
    "on",
    "of",
    "the",
    "to",
    "in",
}

TOKEN_SYNONYMS = {
    "ball": "sphere",
    "balls": "sphere",
    "spheres": "sphere",
    "orb": "sphere",
    "cap": "top",
    "topper": "top",
    "post": "pillar",
    "posts": "pillar",
    "towers": "tower",
    "pillars": "pillar",
    "uprights": "pillar",
    "upright": "pillar",
    "cylinders": "cylinder",
    "twin": "two",
    "double": "two",
    "pair": "two",
    "paired": "two",
    "pedestal": "base",
    "platform": "base",
    "platforms": "platform",
    "stand": "base",
    "blocks": "block",
    "cubes": "block",
    "pyramids": "pyramid",
    "bridge": "beam",
    "bar": "beam",
    "crossbar": "beam",
    "joined": "beam",
    "connected": "beam",
    "overhead": "beam",
    "capped": "top",
    "caps": "top",
    "topped": "top",
    "matching": "two",
    "sloped": "ramp",
    "slope": "ramp",
    "wedge": "ramp",
    "slanted": "ramp",
    "angled": "ramp",
    "supports": "support",
    "supported": "support",
    "carrying": "support",
    "holding": "support",
    "supporting": "support",
    "stepped": "step",
    "levels": "level",
    "steps": "step",
    "tiers": "tier",
    "tiered": "tier",
    "layered": "tier",
    "tips": "tip",
    "ends": "end",
    "centered": "center",
    "resting": "bridge",
    "spanning": "bridge",
    "across": "bridge",
    "pushed": "offset",
    "aside": "offset",
}

RECIPE_HINTS = {
    "stacked_tower": {"base", "cylinder", "pillar", "sphere", "top", "tower"},
    "dual_cylinders": {"base", "two", "cylinder", "pillar", "post"},
    "sphere_on_base": {"base", "sphere", "top"},
    "dual_spheres_base": {"base", "two", "sphere", "support"},
    "offset_blocks": {"block", "offset", "stacked", "shifted"},
    "sphere_bridge": {"two", "sphere", "beam", "bridge", "support"},
    "arch_posts": {"two", "pillar", "beam", "arch", "frame"},
    "ramp_tower": {"ramp", "cylinder", "pillar", "sphere", "top"},
    "pyramid_platform": {"base", "pyramid", "top"},
    "side_spheres_bar": {"beam", "sphere", "side", "post"},
    "stepped_platform": {"step", "tiered", "base", "platform"},
    "stepped_pyramid": {"step", "tier", "pyramid", "base", "platform"},
    "stepped_pyramid_pair": {"step", "tier", "pyramid", "two", "base"},
    "pyramid_pair": {"two", "pyramid", "base"},
    "cylinder_bridge": {"two", "cylinder", "beam", "bridge", "support"},
    "pyramid_tower": {"base", "pyramid", "sphere", "top", "tower"},
    "stepped_tower": {"step", "tier", "cylinder", "sphere", "tower", "base"},
    "pyramid_bridge": {"two", "pyramid", "beam", "bridge", "base"},
    "tower_bridge": {"two", "cylinder", "sphere", "beam", "tower", "base"},
    "capped_arch_posts": {"two", "pillar", "beam", "sphere", "frame", "arch"},
    "stepped_pyramid_bridge": {"step", "tier", "pyramid", "two", "beam", "base"},
}

SHAPE_PARAM_BLEND = 0.35
LAYOUT_PARAM_BLEND = 0.15


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "composite_prediction"


def load_composite_inference_bundle(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
) -> CompositeInferenceBundle:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    artifact = torch.load(dataset_artifact_path, map_location="cpu")
    model = CompositeSequenceNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    encoder = VocabularyEncoder.from_dict(artifact["text_vocab"])
    op_id_to_name = {index: name for name, index in artifact["op_vocab"].items()}
    return CompositeInferenceBundle(
        model=model,
        encoder=encoder,
        op_id_to_name=op_id_to_name,
        max_prompt_length=int(artifact["max_prompt_length"]),
        max_ops=int(artifact["max_ops"]),
        examples=artifact["examples"],
        heldout_examples=artifact.get("heldout_examples", []),
        composite_param_feature_order=artifact.get("composite_param_feature_order"),
        composite_param_stats=artifact.get("composite_param_stats"),
    )


def _normalize_tokens(encoder: VocabularyEncoder, text: str) -> set[str]:
    tokens = set()
    for token in encoder.tokenize(text):
        normalized = TOKEN_SYNONYMS.get(token, token)
        if normalized and normalized not in STOPWORDS:
            tokens.add(normalized)
    return tokens


def _prompt_similarity(encoder: VocabularyEncoder, left: str, right: str) -> float:
    left_tokens = _normalize_tokens(encoder, left)
    right_tokens = _normalize_tokens(encoder, right)
    if not left_tokens and not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)


def _operation_similarity(bundle: CompositeInferenceBundle, predicted_ids: list[int], example: dict) -> float:
    predicted_ops = [
        bundle.op_id_to_name[index]
        for index in predicted_ids
        if bundle.op_id_to_name.get(index) != "<pad>"
    ]
    example_ops = [
        bundle.op_id_to_name[index]
        for index in example["op_sequence"]
        if bundle.op_id_to_name.get(index) != "<pad>"
    ]
    if not predicted_ops and not example_ops:
        return 1.0
    max_len = max(len(predicted_ops), len(example_ops), 1)
    positional_matches = sum(
        1 for left, right in zip(predicted_ops, example_ops, strict=False) if left == right
    ) / max_len
    set_union = set(predicted_ops) | set(example_ops)
    set_matches = len(set(predicted_ops) & set(example_ops)) / max(len(set_union), 1)
    return 0.6 * positional_matches + 0.4 * set_matches


def _recipe_hint_similarity(bundle: CompositeInferenceBundle, prompt: str, recipe_name: str) -> float:
    prompt_tokens = _normalize_tokens(bundle.encoder, prompt)
    hint_tokens = RECIPE_HINTS.get(recipe_name, set())
    if not prompt_tokens or not hint_tokens:
        return 0.0
    return len(prompt_tokens & hint_tokens) / len(hint_tokens)


def _recipe_cue_bonus(prompt_tokens: set[str], recipe_name: str) -> float:
    bonus = 0.0
    if recipe_name == "sphere_bridge":
        if "sphere" in prompt_tokens and ("bridge" in prompt_tokens or ("beam" in prompt_tokens and "support" in prompt_tokens)):
            bonus += 0.8
        if {"pillar", "tower", "side", "center", "single", "tip", "end"} & prompt_tokens:
            bonus -= 0.45
    elif recipe_name == "side_spheres_bar":
        if ("beam" in prompt_tokens and {"pillar", "side", "center", "single", "tip", "end"} & prompt_tokens and ("sphere" in prompt_tokens or {"tip", "end"} & prompt_tokens)):
            bonus += 0.9
        if "bridge" in prompt_tokens and "support" in prompt_tokens and not ({"pillar", "center", "single"} & prompt_tokens):
            bonus -= 0.35
    elif recipe_name == "arch_posts":
        if "beam" in prompt_tokens and {"arch", "frame", "pillar", "upright", "vertical"} & prompt_tokens:
            bonus += 0.9
        if "beam" in prompt_tokens and {"support", "block", "square"} & prompt_tokens and "pyramid" not in prompt_tokens:
            bonus += 0.65
        if {"arch", "frame"} & prompt_tokens and "top" in prompt_tokens:
            bonus -= 0.45
        if "beam" in prompt_tokens and "frame" in prompt_tokens and "round" in prompt_tokens and "pillar" in prompt_tokens:
            bonus -= 0.55
        if "tower" in prompt_tokens:
            bonus -= 0.7
        if "beam" in prompt_tokens and "top" in prompt_tokens and {"round", "tower", "cylinder"} & prompt_tokens:
            bonus -= 0.8
        if "round" in prompt_tokens or "cylinder" in prompt_tokens:
            bonus -= 0.35
        if "sphere" in prompt_tokens:
            bonus -= 0.5
    elif recipe_name == "dual_cylinders":
        if "cylinder" in prompt_tokens and "two" in prompt_tokens and {"base", "pillar", "platform"} & prompt_tokens and not {"beam", "top"} & prompt_tokens:
            bonus += 0.9
        if {"step", "tiered", "level"} & prompt_tokens:
            bonus -= 0.4
    elif recipe_name == "stepped_platform":
        if {"step", "tiered", "level", "tier"} & prompt_tokens or ({"stacked", "platform"} <= prompt_tokens):
            bonus += 0.9
        if {"cylinder", "sphere", "pillar", "tower", "top", "pyramid"} & prompt_tokens:
            bonus -= 0.4
    elif recipe_name == "stepped_pyramid":
        if ("step" in prompt_tokens or "tier" in prompt_tokens) and "pyramid" in prompt_tokens and ("base" in prompt_tokens or "platform" in prompt_tokens or "pedestal" in prompt_tokens):
            bonus += 0.95
        if "two" in prompt_tokens or {"side", "each"} & prompt_tokens:
            bonus -= 0.55
        if {"cylinder", "sphere", "pillar", "tower"} & prompt_tokens:
            bonus -= 0.5
    elif recipe_name == "stepped_pyramid_pair":
        if ("step" in prompt_tokens or "tier" in prompt_tokens) and "pyramid" in prompt_tokens and ("two" in prompt_tokens or {"pair", "twin", "each", "side", "matching"} & prompt_tokens):
            bonus += 1.0
        if {"beam", "bridge"} & prompt_tokens:
            bonus -= 0.45
    elif recipe_name == "ramp_tower":
        if "ramp" in prompt_tokens and {"cylinder", "pillar"} & prompt_tokens and {"sphere", "top"} & prompt_tokens:
            bonus += 0.9
    elif recipe_name == "stacked_tower":
        if {"step", "tier", "ramp"} & prompt_tokens:
            bonus -= 0.85
        if (
            {"cylinder", "pillar", "tower"} & prompt_tokens
            and "sphere" in prompt_tokens
            and "ramp" not in prompt_tokens
            and ("top" in prompt_tokens or "base" in prompt_tokens or "center" in prompt_tokens)
        ):
            bonus += 0.6
    elif recipe_name == "sphere_on_base":
        if "sphere" in prompt_tokens and "base" in prompt_tokens and not {"pillar", "cylinder", "ramp", "beam", "bridge"} & prompt_tokens:
            bonus += 0.8
        if "two" in prompt_tokens:
            bonus -= 0.75
        if {"side", "each"} <= prompt_tokens:
            bonus -= 0.65
    elif recipe_name == "dual_spheres_base":
        if (
            "sphere" in prompt_tokens
            and "base" in prompt_tokens
            and ("two" in prompt_tokens or {"side", "each"} <= prompt_tokens)
            and not {"beam", "bridge", "pillar", "cylinder"} & prompt_tokens
        ):
            bonus += 0.95
        if {"beam", "bridge"} & prompt_tokens:
            bonus -= 0.6
    elif recipe_name == "cylinder_bridge":
        if (({"cylinder", "beam"} <= prompt_tokens) or ("beam" in prompt_tokens and "round" in prompt_tokens and "pillar" in prompt_tokens)) and ({"bridge", "support", "frame"} & prompt_tokens):
            bonus += 0.9
        if "beam" in prompt_tokens and "frame" in prompt_tokens and "round" in prompt_tokens and "pillar" in prompt_tokens:
            bonus += 0.45
        if "sphere" in prompt_tokens:
            bonus -= 0.45
        if {"tower", "top"} & prompt_tokens and ("sphere" in prompt_tokens or "round" in prompt_tokens):
            bonus -= 0.75
    elif recipe_name == "pyramid_platform":
        if ("two" in prompt_tokens or {"side", "each"} & prompt_tokens or "beam" in prompt_tokens or "bridge" in prompt_tokens):
            bonus -= 0.8
        if {"top", "block"} <= prompt_tokens and ("two" in prompt_tokens or {"side", "each", "support", "bridge"} & prompt_tokens):
            bonus -= 0.5
    elif recipe_name == "pyramid_tower":
        if "pyramid" in prompt_tokens and (("sphere" in prompt_tokens) or ("round" in prompt_tokens and "top" in prompt_tokens) or "tower" in prompt_tokens) and ({"tower", "top", "cap"} & prompt_tokens) and ("base" in prompt_tokens or "platform" in prompt_tokens or "pedestal" in prompt_tokens or "tower" in prompt_tokens):
            bonus += 0.9
    elif recipe_name == "pyramid_pair":
        if "pyramid" in prompt_tokens and "base" in prompt_tokens and ("two" in prompt_tokens or {"side", "each"} & prompt_tokens):
            bonus += 0.85
        if {"beam", "bridge"} & prompt_tokens or ({"top", "block"} <= prompt_tokens):
            bonus -= 0.65
        if {"step", "tier"} & prompt_tokens:
            bonus -= 0.5
    elif recipe_name == "stepped_tower":
        if ("step" in prompt_tokens or "tier" in prompt_tokens) and {"cylinder", "pillar", "tower"} & prompt_tokens and ("sphere" in prompt_tokens or "top" in prompt_tokens or "round" in prompt_tokens or "center" in prompt_tokens):
            bonus += 0.95
    elif recipe_name == "pyramid_bridge":
        has_bridge_structure = (
            ("beam" in prompt_tokens and ("two" in prompt_tokens or {"bridge", "support", "side", "each"} & prompt_tokens))
            or ({"top", "block"} <= prompt_tokens and ("two" in prompt_tokens or {"bridge", "support", "side", "each"} & prompt_tokens))
        )
        if "pyramid" in prompt_tokens and has_bridge_structure:
            bonus += 0.9
        if "pyramid" not in prompt_tokens:
            bonus -= 0.8
        if {"step", "tier"} & prompt_tokens:
            bonus -= 0.45
    elif recipe_name == "tower_bridge":
        if "beam" in prompt_tokens and "tower" in prompt_tokens and ("two" in prompt_tokens or {"pair", "twin"} & prompt_tokens):
            bonus += 0.75
        if "beam" in prompt_tokens and "sphere" in prompt_tokens and ({"tower", "pillar", "cylinder"} & prompt_tokens) and ("two" in prompt_tokens or {"pair", "twin"} & prompt_tokens):
            bonus += 1.0
        if "beam" in prompt_tokens and "top" in prompt_tokens and "round" in prompt_tokens and ({"tower", "pillar", "cylinder"} & prompt_tokens) and ("two" in prompt_tokens or {"pair", "twin"} & prompt_tokens):
            bonus += 0.95
        if "base" in prompt_tokens and "beam" in prompt_tokens and "sphere" in prompt_tokens and {"side", "each"} & prompt_tokens:
            bonus += 0.55
        if {"arch", "frame", "square", "block"} & prompt_tokens and "cylinder" not in prompt_tokens and "sphere" not in prompt_tokens:
            bonus -= 0.75
    elif recipe_name == "capped_arch_posts":
        if ({"arch", "frame"} & prompt_tokens) and ("sphere" in prompt_tokens or "top" in prompt_tokens or "round" in prompt_tokens):
            bonus += 0.95
        if "beam" in prompt_tokens and ({"arch", "frame", "square", "block"} & prompt_tokens) and ("sphere" in prompt_tokens or "top" in prompt_tokens or "round" in prompt_tokens) and ("two" in prompt_tokens or {"pair", "twin"} & prompt_tokens):
            bonus += 0.95
        if "tower" in prompt_tokens and "square" in prompt_tokens and ("top" in prompt_tokens or "round" in prompt_tokens):
            bonus += 0.55
        if "cylinder" in prompt_tokens:
            bonus -= 0.55
    elif recipe_name == "stepped_pyramid_bridge":
        if ("step" in prompt_tokens or "tier" in prompt_tokens) and "pyramid" in prompt_tokens and ("beam" in prompt_tokens or "bridge" in prompt_tokens) and ("two" in prompt_tokens or {"pair", "twin", "each", "side"} & prompt_tokens):
            bonus += 1.0
        if {"cylinder", "sphere", "tower"} & prompt_tokens:
            bonus -= 0.4
    elif recipe_name == "offset_blocks":
        if "block" in prompt_tokens and {"offset", "shifted", "sideways"} & prompt_tokens:
            bonus += 0.8
        if "block" in prompt_tokens and "step" in prompt_tokens and "base" not in prompt_tokens and "platform" not in prompt_tokens:
            bonus += 0.45
    return bonus


def _rule_recipe_candidates(bundle: CompositeInferenceBundle, prompt: str) -> set[str]:
    tokens = _normalize_tokens(bundle.encoder, prompt)
    raw_prompt = prompt.lower()
    candidates: set[str] = set()
    has_step_cue = bool({"step", "tier", "level"} & tokens)
    has_ramp_cue = "ramp" in tokens

    if (
        {"base", "pillar", "top"} <= tokens
        or {"base", "cylinder", "top"} <= tokens
        or {"tower", "sphere", "top"} <= tokens
        or {"tower", "base", "sphere"} <= tokens
        or {"base", "pillar", "sphere"} <= tokens
        or {"base", "center", "pillar", "sphere"} <= tokens
    ) and not has_step_cue and not has_ramp_cue:
        candidates.add("stacked_tower")
    if ({"two", "cylinder", "base"} <= tokens or {"two", "cylinder", "platform"} <= tokens or {"two", "cylinder", "pedestal"} <= tokens or {"two", "pillar", "base"} <= tokens):
        candidates.add("dual_cylinders")
    if "sphere" in tokens and "base" in tokens and ("two" in tokens or {"side", "each"} <= tokens) and not {"beam", "bridge", "pillar", "cylinder", "tower"} & tokens:
        candidates.add("dual_spheres_base")
    if ({"offset", "block"} <= tokens) or ("shifted" in tokens and "block" in tokens) or ({"upper", "lower", "block"} <= tokens) or ({"step", "block"} <= tokens and "base" not in tokens and "platform" not in tokens):
        candidates.add("offset_blocks")
    if "sphere" in tokens and ({"bridge", "beam"} & tokens) and ({"two", "support"} & tokens) and not ({"pillar", "side", "center", "single", "tip", "end"} & tokens):
        candidates.add("sphere_bridge")
    if (
        ("cylinder" in tokens or ("round" in tokens and "pillar" in tokens))
        and (({"bridge", "beam"} & tokens) or ({"top", "block"} <= tokens))
        and ({"two", "support", "frame"} & tokens)
        and not ("round" in tokens and "top" in tokens and "frame" not in tokens)
    ):
        candidates.add("cylinder_bridge")
    if (
        ("arch" in tokens and "cylinder" not in tokens)
        or ("frame" in tokens and "round" not in tokens and "tier" not in tokens and "cylinder" not in tokens)
        or (
            "beam" in tokens
            and ("two" in tokens or {"support", "square", "block"} & tokens)
            and {"pillar", "upright", "vertical", "support", "square", "block"} & tokens
            and "sphere" not in tokens
            and "round" not in tokens
            and "tower" not in tokens
            and "cylinder" not in tokens
            and "pyramid" not in tokens
            and "capped" not in raw_prompt
        )
    ):
        candidates.add("arch_posts")
    if "ramp" in tokens and ("pillar" in tokens or "cylinder" in tokens) and ("sphere" in tokens or "top" in tokens):
        candidates.add("ramp_tower")
    if "pyramid" in tokens and ("two" in tokens or ({"side", "each"} & tokens and "base" in tokens)) and not has_step_cue and not ({"beam", "bridge"} & tokens or ({"top", "block"} <= tokens)):
        candidates.add("pyramid_pair")
    elif (
        "pyramid" in tokens
        and "base" in tokens
        and not has_step_cue
        and "two" not in tokens
        and not ({"side", "each"} & tokens)
        and "beam" not in tokens
        and "bridge" not in tokens
        and not (("sphere" in tokens) or ("round" in tokens and "top" in tokens))
    ):
        candidates.add("pyramid_platform")
    if has_step_cue and {"cylinder", "pillar", "tower"} & tokens and ("sphere" in tokens or "top" in tokens or "round" in tokens or "center" in tokens):
        candidates.add("stepped_tower")
    if has_step_cue and "pyramid" in tokens and ("base" in tokens or "platform" in tokens or "pedestal" in tokens) and "two" not in tokens and not {"cylinder", "sphere", "pillar", "tower"} & tokens:
        candidates.add("stepped_pyramid")
    if has_step_cue and "pyramid" in tokens and ("two" in tokens or {"side", "each", "matching"} & tokens) and ("base" in tokens or "platform" in tokens or "pedestal" in tokens):
        candidates.add("stepped_pyramid_pair")
    if "pyramid" in tokens and (
        ("beam" in tokens and ("two" in tokens or {"bridge", "support", "side", "each"} & tokens))
        or ({"top", "block"} <= tokens and ("two" in tokens or {"bridge", "support", "side", "each"} & tokens))
    ):
        candidates.add("pyramid_bridge")
    if (
        "beam" in tokens
        and ("sphere" in tokens or ("round" in tokens and "top" in tokens) or "tower" in tokens or "capped" in raw_prompt)
        and ("two" in tokens or {"side", "each"} & tokens or {"pair", "twin"} & tokens)
        and {"tower", "pillar", "cylinder", "base"} & tokens
    ):
        candidates.add("tower_bridge")
    if "beam" in tokens and "tower" in tokens and ("two" in tokens or {"pair", "twin"} & tokens):
        candidates.add("tower_bridge")
    if (
        (
            ({"arch", "frame"} & tokens and ("top" in tokens or "round" in tokens or "capped" in raw_prompt))
            or (
                "beam" in tokens
                and ("sphere" in tokens or "top" in tokens or "round" in tokens or "capped" in raw_prompt)
                and ("two" in tokens or {"pair", "twin"} & tokens)
                and {"arch", "frame", "square", "block", "pillar"} & tokens
            )
        )
        and "cylinder" not in tokens
    ):
        candidates.add("capped_arch_posts")
    if "beam" in tokens and {"pillar", "side", "center", "single", "tip", "end"} & tokens and ("sphere" in tokens or {"tip", "end"} & tokens):
        candidates.add("side_spheres_bar")
    if (
        "step" in tokens
        or "tiered" in tokens
        or "level" in tokens
        or "tier" in tokens
        or ({"stacked", "platform"} <= tokens)
    ) and not ({"cylinder", "pillar", "tower", "sphere", "top", "round", "pyramid"} & tokens) and not ("block" in tokens and "base" not in tokens and "platform" not in tokens):
        candidates.add("stepped_platform")
    if "sphere" in tokens and "base" in tokens and "two" not in tokens and not ({"side", "each"} <= tokens) and not {"pillar", "cylinder", "ramp", "beam", "bridge", "tower"} & tokens:
        candidates.add("sphere_on_base")
    if "pyramid" in tokens and (("sphere" in tokens) or ("round" in tokens and "top" in tokens) or "tower" in tokens) and ("base" in tokens or "platform" in tokens or "pedestal" in tokens or "tower" in tokens):
        candidates.add("pyramid_tower")
    if has_step_cue and "pyramid" in tokens and ("beam" in tokens or "bridge" in tokens or ({"top", "block"} <= tokens)) and ("two" in tokens or {"pair", "twin", "each", "side"} & tokens):
        candidates.add("stepped_pyramid_bridge")
    return candidates


def _select_template(bundle: CompositeInferenceBundle, prompt: str, predicted_ids: list[int]) -> dict:
    preferred_recipes = _rule_recipe_candidates(bundle, prompt)
    candidate_examples = (
        [example for example in bundle.examples if example["recipe_name"] in preferred_recipes]
        if preferred_recipes
        else bundle.examples
    )
    if not candidate_examples:
        candidate_examples = bundle.examples
    prompt_tokens = _normalize_tokens(bundle.encoder, prompt)

    def score(example: dict) -> float:
        op_score = _operation_similarity(bundle, predicted_ids, example)
        prompt_score = _prompt_similarity(bundle.encoder, prompt, example["prompt"])
        hint_score = _recipe_hint_similarity(bundle, prompt, example["recipe_name"])
        cue_bonus = _recipe_cue_bonus(prompt_tokens, example["recipe_name"])
        return (0.30 * op_score) + (0.25 * prompt_score) + (0.30 * hint_score) + (0.15 * max(cue_bonus, -1.0))

    return max(candidate_examples, key=score)


def _scale_param(operation: dict | None, field_name: str, default: float = 1.0) -> float:
    if not operation:
        return default
    return float(operation.get("params", {}).get(field_name, default))


def _transform_value(operation: dict, field_name: str, default: float = 0.0) -> float:
    return float(operation.get("transform", {}).get(field_name, default))


def _set_transform(operation: dict, *, x: float | None = None, y: float | None = None, z: float | None = None) -> None:
    operation.setdefault("transform", {})
    if x is not None:
        operation["transform"]["x"] = round(float(x), 3)
    if y is not None:
        operation["transform"]["y"] = round(float(y), 3)
    if z is not None:
        operation["transform"]["z"] = round(float(z), 3)


def _stabilize_recipe_operations(recipe_name: str, operations: list[dict]) -> list[dict]:
    adjusted = copy.deepcopy(operations)

    if recipe_name == "sphere_on_base" and len(adjusted) >= 3:
        base_op, maybe_scale, sphere_op = adjusted[0], adjusted[1], adjusted[2]
        if base_op["op"] == "add_cube" and sphere_op["op"] == "add_sphere":
            base_width = float(base_op["params"]["width"])
            base_height = base_width * _scale_param(maybe_scale if maybe_scale["op"] == "scale" else None, "sy")
            base_x = _transform_value(base_op, "x")
            base_y = _transform_value(base_op, "y")
            base_z = _transform_value(base_op, "z")
            sphere_radius = float(sphere_op["params"]["radius"])
            _set_transform(
                sphere_op,
                x=base_x,
                y=base_y + (base_height / 2.0) + sphere_radius,
                z=base_z,
            )

    elif recipe_name == "sphere_bridge" and len(adjusted) >= 4:
        left_sphere, right_sphere, bridge_op, bridge_scale = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if left_sphere["op"] == "add_sphere" and right_sphere["op"] == "add_sphere" and bridge_op["op"] == "add_cube":
            left_radius = float(left_sphere["params"]["radius"])
            right_radius = float(right_sphere["params"]["radius"])
            span = max(abs(_transform_value(left_sphere, "x")), abs(_transform_value(right_sphere, "x")), max(left_radius, right_radius) * 1.4)
            sphere_y = max(_transform_value(left_sphere, "y"), _transform_value(right_sphere, "y"))
            _set_transform(left_sphere, x=-span, y=sphere_y)
            _set_transform(right_sphere, x=span, y=sphere_y)
            bridge_height = float(bridge_op["params"]["width"]) * _scale_param(bridge_scale if bridge_scale["op"] == "scale" else None, "sy")
            bridge_y = sphere_y + max(left_radius, right_radius) + (bridge_height / 2.0)
            _set_transform(bridge_op, x=0.0, y=bridge_y, z=0.0)

    elif recipe_name == "dual_spheres_base" and len(adjusted) >= 3:
        base_op, left_sphere, right_sphere = adjusted[0], adjusted[1], adjusted[2]
        if base_op["op"] == "add_rectangular_prism" and left_sphere["op"] == "add_sphere" and right_sphere["op"] == "add_sphere":
            base_height = float(base_op["params"]["height"])
            left_radius = float(left_sphere["params"]["radius"])
            right_radius = float(right_sphere["params"]["radius"])
            span = max(
                abs(_transform_value(left_sphere, "x")),
                abs(_transform_value(right_sphere, "x")),
                float(base_op["params"]["width"]) * 0.18,
            )
            sphere_y = (base_height / 2.0) + max(left_radius, right_radius)
            _set_transform(base_op, x=0.0, y=0.0, z=0.0)
            _set_transform(left_sphere, x=-span, y=sphere_y, z=0.0)
            _set_transform(right_sphere, x=span, y=sphere_y, z=0.0)

    elif recipe_name == "side_spheres_bar" and len(adjusted) >= 5:
        bar_op, left_sphere, right_sphere, post_op = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if bar_op["op"] == "add_rectangular_prism" and left_sphere["op"] == "add_sphere" and right_sphere["op"] == "add_sphere":
            bar_x = _transform_value(bar_op, "x")
            bar_y = _transform_value(bar_op, "y")
            bar_z = _transform_value(bar_op, "z")
            left_radius = float(left_sphere["params"]["radius"])
            right_radius = float(right_sphere["params"]["radius"])
            span = max(
                abs(_transform_value(left_sphere, "x") - bar_x),
                abs(_transform_value(right_sphere, "x") - bar_x),
                (float(bar_op["params"]["width"]) / 2.0) + max(left_radius, right_radius) * 0.15,
            )
            _set_transform(left_sphere, x=bar_x - span, y=bar_y, z=bar_z)
            _set_transform(right_sphere, x=bar_x + span, y=bar_y, z=bar_z)
            if post_op["op"] == "add_cube":
                _set_transform(post_op, x=bar_x, z=bar_z)

    elif recipe_name == "dual_cylinders" and len(adjusted) >= 4:
        base_op, maybe_scale, left_cylinder, right_cylinder = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if base_op["op"] == "add_cube" and left_cylinder["op"] == "add_cylinder" and right_cylinder["op"] == "add_cylinder":
            base_width = float(base_op["params"]["width"]) * _scale_param(maybe_scale if maybe_scale["op"] == "scale" else None, "sx")
            base_height = float(base_op["params"]["width"]) * _scale_param(maybe_scale if maybe_scale["op"] == "scale" else None, "sy")
            base_y = _transform_value(base_op, "y")
            span = max(abs(_transform_value(left_cylinder, "x")), abs(_transform_value(right_cylinder, "x")), base_width * 0.18)
            left_height = float(left_cylinder["params"]["height"])
            right_height = float(right_cylinder["params"]["height"])
            shared_center_y = base_y + (base_height / 2.0) + (max(left_height, right_height) / 2.0)
            _set_transform(left_cylinder, x=-span, y=shared_center_y)
            _set_transform(right_cylinder, x=span, y=shared_center_y)

    elif recipe_name == "offset_blocks" and len(adjusted) >= 4:
        lower_op, lower_scale, upper_op, upper_scale = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if lower_op["op"] == "add_cube" and upper_op["op"] == "add_cube":
            lower_width = float(lower_op["params"]["width"]) * _scale_param(lower_scale if lower_scale["op"] == "scale" else None, "sx")
            lower_height = float(lower_op["params"]["width"]) * _scale_param(lower_scale if lower_scale["op"] == "scale" else None, "sy")
            upper_height = float(upper_op["params"]["width"]) * _scale_param(upper_scale if upper_scale["op"] == "scale" else None, "sy")
            target_offset = max(abs(_transform_value(upper_op, "x") - _transform_value(lower_op, "x")), lower_width * 0.25)
            direction = -1.0 if _transform_value(upper_op, "x") < _transform_value(lower_op, "x") else 1.0
            _set_transform(
                upper_op,
                x=_transform_value(lower_op, "x") + (direction * target_offset),
                y=_transform_value(lower_op, "y") + (lower_height / 2.0) + (upper_height / 2.0),
                z=_transform_value(lower_op, "z"),
            )

    elif recipe_name == "stacked_tower" and len(adjusted) >= 4:
        base_op, maybe_scale, pillar_op, top_op = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if base_op["op"] == "add_cube" and pillar_op["op"] == "add_cylinder" and top_op["op"] == "add_sphere":
            base_width = float(base_op["params"]["width"])
            base_height = base_width * _scale_param(maybe_scale if maybe_scale["op"] == "scale" else None, "sy")
            base_x = _transform_value(base_op, "x")
            base_y = _transform_value(base_op, "y")
            base_z = _transform_value(base_op, "z")
            pillar_height = float(pillar_op["params"]["height"])
            sphere_radius = float(top_op["params"]["radius"])
            pillar_y = base_y + (base_height / 2.0) + (pillar_height / 2.0)
            _set_transform(pillar_op, x=base_x, y=pillar_y, z=base_z)
            _set_transform(top_op, x=base_x, y=pillar_y + (pillar_height / 2.0) + sphere_radius, z=base_z)

    elif recipe_name == "ramp_tower" and len(adjusted) >= 3:
        wedge_op, pillar_op, top_op = adjusted[0], adjusted[1], adjusted[2]
        if wedge_op["op"] == "add_wedge" and pillar_op["op"] == "add_cylinder" and top_op["op"] == "add_sphere":
            wedge_x = _transform_value(wedge_op, "x")
            wedge_y = _transform_value(wedge_op, "y")
            wedge_z = _transform_value(wedge_op, "z")
            wedge_height = float(wedge_op["params"]["height"])
            pillar_height = float(pillar_op["params"]["height"])
            sphere_radius = float(top_op["params"]["radius"])
            pillar_x = _transform_value(pillar_op, "x")
            pillar_y = wedge_y + (wedge_height / 2.0) + (pillar_height / 2.0)
            _set_transform(pillar_op, x=pillar_x if abs(pillar_x) > 0.0 else wedge_x, y=pillar_y, z=wedge_z)
            _set_transform(top_op, x=_transform_value(pillar_op, "x"), y=pillar_y + (pillar_height / 2.0) + sphere_radius, z=wedge_z)

    elif recipe_name == "cylinder_bridge" and len(adjusted) >= 4:
        left_cylinder, right_cylinder, bridge_op, bridge_scale = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if left_cylinder["op"] == "add_cylinder" and right_cylinder["op"] == "add_cylinder" and bridge_op["op"] == "add_cube":
            left_height = float(left_cylinder["params"]["height"])
            right_height = float(right_cylinder["params"]["height"])
            shared_center_y = max(left_height, right_height) / 2.0
            span = max(abs(_transform_value(left_cylinder, "x")), abs(_transform_value(right_cylinder, "x")), float(left_cylinder["params"]["radius"]) * 2.5)
            _set_transform(left_cylinder, x=-span, y=shared_center_y, z=0.0)
            _set_transform(right_cylinder, x=span, y=shared_center_y, z=0.0)
            bridge_height = float(bridge_op["params"]["width"]) * _scale_param(bridge_scale if bridge_scale["op"] == "scale" else None, "sy")
            _set_transform(bridge_op, x=0.0, y=max(left_height, right_height) + (bridge_height / 2.0), z=0.0)

    elif recipe_name == "pyramid_tower" and len(adjusted) >= 3:
        base_op, pyramid_op, top_op = adjusted[0], adjusted[1], adjusted[2]
        if base_op["op"] == "add_rectangular_prism" and pyramid_op["op"] == "add_pyramid" and top_op["op"] == "add_sphere":
            base_height = float(base_op["params"]["height"])
            pyramid_height = float(pyramid_op["params"]["height"])
            sphere_radius = float(top_op["params"]["radius"])
            base_x = _transform_value(base_op, "x")
            base_y = _transform_value(base_op, "y")
            base_z = _transform_value(base_op, "z")
            pyramid_y = base_y + (base_height / 2.0) + (pyramid_height / 2.0)
            _set_transform(pyramid_op, x=base_x, y=pyramid_y, z=base_z)
            _set_transform(top_op, x=base_x, y=pyramid_y + (pyramid_height / 2.0) + sphere_radius, z=base_z)

    elif recipe_name == "stepped_tower" and len(adjusted) >= 5:
        base1, base2, base3, pillar_op, top_op = adjusted[0], adjusted[1], adjusted[2], adjusted[3], adjusted[4]
        if (
            base1["op"] == "add_rectangular_prism"
            and base2["op"] == "add_rectangular_prism"
            and base3["op"] == "add_rectangular_prism"
            and pillar_op["op"] == "add_cylinder"
            and top_op["op"] == "add_sphere"
        ):
            h1 = float(base1["params"]["height"])
            h2 = float(base2["params"]["height"])
            h3 = float(base3["params"]["height"])
            pillar_h = float(pillar_op["params"]["height"])
            sphere_r = float(top_op["params"]["radius"])
            _set_transform(base1, x=0.0, y=0.0, z=0.0)
            _set_transform(base2, x=0.0, y=(h1 / 2.0) + (h2 / 2.0), z=0.0)
            _set_transform(base3, x=0.0, y=h1 + (h2 / 2.0) + (h3 / 2.0), z=0.0)
            pillar_y = h1 + h2 + (h3 / 2.0) + (pillar_h / 2.0)
            _set_transform(pillar_op, x=0.0, y=pillar_y, z=0.0)
            _set_transform(top_op, x=0.0, y=pillar_y + (pillar_h / 2.0) + sphere_r, z=0.0)

    elif recipe_name == "stepped_pyramid" and len(adjusted) >= 4:
        base1, base2, base3, pyramid_op = adjusted[0], adjusted[1], adjusted[2], adjusted[3]
        if (
            base1["op"] == "add_rectangular_prism"
            and base2["op"] == "add_rectangular_prism"
            and base3["op"] == "add_rectangular_prism"
            and pyramid_op["op"] == "add_pyramid"
        ):
            h1 = float(base1["params"]["height"])
            h2 = float(base2["params"]["height"])
            h3 = float(base3["params"]["height"])
            pyramid_h = float(pyramid_op["params"]["height"])
            _set_transform(base1, x=0.0, y=0.0, z=0.0)
            _set_transform(base2, x=0.0, y=(h1 / 2.0) + (h2 / 2.0), z=0.0)
            _set_transform(base3, x=0.0, y=h1 + (h2 / 2.0) + (h3 / 2.0), z=0.0)
            pyramid_y = h1 + h2 + (h3 / 2.0) + (pyramid_h / 2.0)
            _set_transform(pyramid_op, x=0.0, y=pyramid_y, z=0.0)

    elif recipe_name == "stepped_pyramid_pair" and len(adjusted) >= 5:
        base1, base2, base3, left_pyramid, right_pyramid = adjusted[0], adjusted[1], adjusted[2], adjusted[3], adjusted[4]
        if (
            base1["op"] == "add_rectangular_prism"
            and base2["op"] == "add_rectangular_prism"
            and base3["op"] == "add_rectangular_prism"
            and left_pyramid["op"] == "add_pyramid"
            and right_pyramid["op"] == "add_pyramid"
        ):
            h1 = float(base1["params"]["height"])
            h2 = float(base2["params"]["height"])
            h3 = float(base3["params"]["height"])
            left_h = float(left_pyramid["params"]["height"])
            right_h = float(right_pyramid["params"]["height"])
            span = max(
                abs(_transform_value(left_pyramid, "x")),
                abs(_transform_value(right_pyramid, "x")),
                float(base3["params"]["width"]) * 0.16,
            )
            _set_transform(base1, x=0.0, y=0.0, z=0.0)
            _set_transform(base2, x=0.0, y=(h1 / 2.0) + (h2 / 2.0), z=0.0)
            _set_transform(base3, x=0.0, y=h1 + (h2 / 2.0) + (h3 / 2.0), z=0.0)
            _set_transform(left_pyramid, x=-span, y=h1 + h2 + (h3 / 2.0) + (left_h / 2.0), z=0.0)
            _set_transform(right_pyramid, x=span, y=h1 + h2 + (h3 / 2.0) + (right_h / 2.0), z=0.0)

    elif recipe_name == "pyramid_bridge" and len(adjusted) >= 5:
        base_op, left_pyramid, right_pyramid, beam_op, beam_scale = adjusted[0], adjusted[1], adjusted[2], adjusted[3], adjusted[4]
        if (
            base_op["op"] == "add_rectangular_prism"
            and left_pyramid["op"] == "add_pyramid"
            and right_pyramid["op"] == "add_pyramid"
            and beam_op["op"] == "add_cube"
        ):
            base_h = float(base_op["params"]["height"])
            pyramid_h = max(float(left_pyramid["params"]["height"]), float(right_pyramid["params"]["height"]))
            beam_h = float(beam_op["params"]["width"]) * _scale_param(beam_scale if beam_scale["op"] == "scale" else None, "sy")
            span = max(abs(_transform_value(left_pyramid, "x")), abs(_transform_value(right_pyramid, "x")), float(base_op["params"]["width"]) * 0.18)
            _set_transform(base_op, x=0.0, y=0.0, z=0.0)
            _set_transform(left_pyramid, x=-span, y=(base_h / 2.0) + (float(left_pyramid["params"]["height"]) / 2.0), z=0.0)
            _set_transform(right_pyramid, x=span, y=(base_h / 2.0) + (float(right_pyramid["params"]["height"]) / 2.0), z=0.0)
            _set_transform(beam_op, x=0.0, y=base_h + pyramid_h + (beam_h / 2.0), z=0.0)

    elif recipe_name == "tower_bridge" and len(adjusted) >= 7:
        base_op, left_cylinder, right_cylinder, left_sphere, right_sphere, beam_op, beam_scale = adjusted[:7]
        if (
            base_op["op"] == "add_rectangular_prism"
            and left_cylinder["op"] == "add_cylinder"
            and right_cylinder["op"] == "add_cylinder"
            and left_sphere["op"] == "add_sphere"
            and right_sphere["op"] == "add_sphere"
            and beam_op["op"] == "add_cube"
        ):
            base_h = float(base_op["params"]["height"])
            left_h = float(left_cylinder["params"]["height"])
            right_h = float(right_cylinder["params"]["height"])
            left_r = float(left_sphere["params"]["radius"])
            right_r = float(right_sphere["params"]["radius"])
            beam_h = float(beam_op["params"]["width"]) * _scale_param(beam_scale if beam_scale["op"] == "scale" else None, "sy")
            span = max(
                abs(_transform_value(left_cylinder, "x")),
                abs(_transform_value(right_cylinder, "x")),
                float(base_op["params"]["width"]) * 0.18,
            )
            _set_transform(base_op, x=0.0, y=0.0, z=0.0)
            _set_transform(left_cylinder, x=-span, y=(base_h / 2.0) + (left_h / 2.0), z=0.0)
            _set_transform(right_cylinder, x=span, y=(base_h / 2.0) + (right_h / 2.0), z=0.0)
            _set_transform(left_sphere, x=-span, y=base_h + left_h + left_r, z=0.0)
            _set_transform(right_sphere, x=span, y=base_h + right_h + right_r, z=0.0)
            _set_transform(beam_op, x=0.0, y=base_h + max(left_h + (left_r * 2.0), right_h + (right_r * 2.0)) + (beam_h / 2.0), z=0.0)

    elif recipe_name == "capped_arch_posts" and len(adjusted) >= 6:
        left_post, right_post, left_cap, right_cap, beam_op, beam_scale = adjusted[:6]
        if (
            left_post["op"] == "add_rectangular_prism"
            and right_post["op"] == "add_rectangular_prism"
            and left_cap["op"] == "add_sphere"
            and right_cap["op"] == "add_sphere"
            and beam_op["op"] == "add_cube"
        ):
            left_h = float(left_post["params"]["height"])
            right_h = float(right_post["params"]["height"])
            left_r = float(left_cap["params"]["radius"])
            right_r = float(right_cap["params"]["radius"])
            beam_h = float(beam_op["params"]["width"]) * _scale_param(beam_scale if beam_scale["op"] == "scale" else None, "sy")
            span = max(abs(_transform_value(left_post, "x")), abs(_transform_value(right_post, "x")), float(left_post["params"]["width"]) * 1.2)
            _set_transform(left_post, x=-span, y=left_h / 2.0, z=0.0)
            _set_transform(right_post, x=span, y=right_h / 2.0, z=0.0)
            _set_transform(left_cap, x=-span, y=left_h + left_r, z=0.0)
            _set_transform(right_cap, x=span, y=right_h + right_r, z=0.0)
            _set_transform(beam_op, x=0.0, y=max(left_h + (left_r * 2.0), right_h + (right_r * 2.0)) + (beam_h / 2.0), z=0.0)

    elif recipe_name == "stepped_pyramid_bridge" and len(adjusted) >= 7:
        base1, base2, base3, left_pyramid, right_pyramid, beam_op, beam_scale = adjusted[:7]
        if (
            base1["op"] == "add_rectangular_prism"
            and base2["op"] == "add_rectangular_prism"
            and base3["op"] == "add_rectangular_prism"
            and left_pyramid["op"] == "add_pyramid"
            and right_pyramid["op"] == "add_pyramid"
            and beam_op["op"] == "add_cube"
        ):
            h1 = float(base1["params"]["height"])
            h2 = float(base2["params"]["height"])
            h3 = float(base3["params"]["height"])
            left_h = float(left_pyramid["params"]["height"])
            right_h = float(right_pyramid["params"]["height"])
            beam_h = float(beam_op["params"]["width"]) * _scale_param(beam_scale if beam_scale["op"] == "scale" else None, "sy")
            span = max(abs(_transform_value(left_pyramid, "x")), abs(_transform_value(right_pyramid, "x")), float(base3["params"]["width"]) * 0.16)
            _set_transform(base1, x=0.0, y=0.0, z=0.0)
            _set_transform(base2, x=0.0, y=(h1 / 2.0) + (h2 / 2.0), z=0.0)
            _set_transform(base3, x=0.0, y=h1 + (h2 / 2.0) + (h3 / 2.0), z=0.0)
            _set_transform(left_pyramid, x=-span, y=h1 + h2 + (h3 / 2.0) + (left_h / 2.0), z=0.0)
            _set_transform(right_pyramid, x=span, y=h1 + h2 + (h3 / 2.0) + (right_h / 2.0), z=0.0)
            _set_transform(beam_op, x=0.0, y=h1 + h2 + h3 + max(left_h, right_h) + (beam_h / 2.0), z=0.0)

    return adjusted


def _predict_composite_prompt_result(bundle: CompositeInferenceBundle, prompt: str) -> CompositePredictionResult:
    token_ids = bundle.encoder.encode(prompt, max_length=bundle.max_prompt_length)
    token_tensor = torch.tensor([token_ids], dtype=torch.long)
    lexical_tensor = torch.tensor([bundle.encoder.encode_lexical_features(prompt)], dtype=torch.float32)
    with torch.no_grad():
        sequence_logits, param_predictions = bundle.model(token_tensor, lexical_features=lexical_tensor)
        predicted_ids = sequence_logits.argmax(dim=-1).squeeze(0).tolist()
    predicted_ops = [bundle.op_id_to_name[index] for index in predicted_ids if bundle.op_id_to_name[index] != "<pad>"]
    template = _select_template(bundle, prompt, predicted_ids)
    template_op_names = [operation["op"] for operation in template["operations"]]
    operations = list(template["operations"])
    reconstruction_mode = "template_fallback"
    used_template_fallback = True

    if bundle.composite_param_stats and bundle.composite_param_feature_order:
        predicted_param_vector = param_predictions.squeeze(0).reshape(-1).tolist()
        template_param_vector = template.get("param_vector")
        if template_param_vector:
            blend_by_feature = {
                "width": SHAPE_PARAM_BLEND,
                "height": SHAPE_PARAM_BLEND,
                "depth": SHAPE_PARAM_BLEND,
                "radius": SHAPE_PARAM_BLEND,
                "inner_radius": SHAPE_PARAM_BLEND,
                "outer_radius": SHAPE_PARAM_BLEND,
                "sx": LAYOUT_PARAM_BLEND,
                "sy": LAYOUT_PARAM_BLEND,
                "sz": LAYOUT_PARAM_BLEND,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
            }
            feature_count = len(bundle.composite_param_feature_order)
            predicted_param_vector = [
                (
                    (1.0 - blend_by_feature[bundle.composite_param_feature_order[index % feature_count]]) * float(template_value)
                    + (blend_by_feature[bundle.composite_param_feature_order[index % feature_count]] * float(predicted_value))
                )
                for index, (template_value, predicted_value) in enumerate(zip(template_param_vector, predicted_param_vector, strict=True))
            ]
        predicted_operations = decode_composite_operations(
            template_op_names,
            predicted_param_vector,
            stats=bundle.composite_param_stats,
            max_ops=bundle.max_ops,
        )
        predicted_operations = _stabilize_recipe_operations(template["recipe_name"], predicted_operations)
        try:
            predicted_mesh = build_composite_mesh(predicted_operations)
            predicted_validation = validate_mesh(predicted_mesh, require_watertight=False, max_triangles=30000, max_extent=200.0)
            if predicted_validation.valid:
                operations = predicted_operations
                reconstruction_mode = "predicted_params"
                used_template_fallback = False
        except (ValueError, KeyError):
            pass

    mesh = build_composite_mesh(operations)
    validation = validate_mesh(mesh, require_watertight=False, max_triangles=30000, max_extent=200.0)
    prediction = CompositePrediction(
        prompt=prompt,
        predicted_ops=predicted_ops,
        template_sample_id=template["id"],
        template_recipe_name=template["recipe_name"],
        template_prompt=template["prompt"],
        operation_count=len(operations),
        valid_mesh=validation.valid,
        reconstruction_mode=reconstruction_mode,
        used_template_fallback=used_template_fallback,
        stl_path=None,
        preview_path=None,
    )
    return CompositePredictionResult(prediction=prediction, operations=operations, mesh=mesh)


def predict_composite_prompt(bundle: CompositeInferenceBundle, prompt: str) -> CompositePrediction:
    return _predict_composite_prompt_result(bundle, prompt).prediction


def predict_composite_prompt_result(bundle: CompositeInferenceBundle, prompt: str) -> CompositePredictionResult:
    return _predict_composite_prompt_result(bundle, prompt)


def run_composite_prompt_inference(
    prompt: str,
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_dir: str | Path,
    render_preview: bool = True,
) -> CompositePrediction:
    bundle = load_composite_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )
    result = _predict_composite_prompt_result(bundle, prompt)
    prediction = result.prediction
    mesh = result.mesh
    output_root = ensure_directory(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{_slugify(prompt)}_{timestamp}"
    stl_path = export_mesh_to_stl(mesh, output_root / f"{stem}.stl")
    preview_path = None
    if render_preview:
        preview_path = render_mesh_preview(mesh, output_root / f"{stem}.png", title=prompt)
    final_prediction = CompositePrediction(
        prompt=prediction.prompt,
        predicted_ops=prediction.predicted_ops,
        template_sample_id=prediction.template_sample_id,
        template_recipe_name=prediction.template_recipe_name,
        template_prompt=prediction.template_prompt,
        operation_count=prediction.operation_count,
        valid_mesh=prediction.valid_mesh,
        reconstruction_mode=prediction.reconstruction_mode,
        used_template_fallback=prediction.used_template_fallback,
        stl_path=Path(stl_path).as_posix(),
        preview_path=Path(preview_path).as_posix() if preview_path else None,
    )
    write_json(Path("outputs/predictions") / f"{stem}.json", final_prediction.model_dump())
    return final_prediction
