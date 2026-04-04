from __future__ import annotations

from src.data_generation.generate_composite_shapes import generate_composite_examples
from src.geometry.composite_builder import build_composite_components, build_composite_mesh
from src.geometry.mesh_validator import validate_mesh
from src.inference.composite_pipeline import (
    _apply_predicted_layout_anchor,
    _rule_recipe_candidates,
    _stabilize_recipe_operations,
    CompositeInferenceBundle,
)
from src.preprocessing.text_encoder import VocabularyEncoder
from src.training.evaluate_composite_prompts import STRUCTURE_CHECKS


def test_build_composite_mesh_with_scale_and_translate():
    operations = [
        {"op": "add_cube", "params": {"width": 10.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "scale", "params": {"sx": 2.0, "sy": 0.5, "sz": 1.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "translate", "params": {}, "transform": {"x": 5.0, "y": 10.0, "z": 0.0}},
        {"op": "add_sphere", "params": {"radius": 4.0}, "transform": {"x": -6.0, "y": 4.0, "z": 0.0}},
    ]
    mesh = build_composite_mesh(operations)
    result = validate_mesh(mesh)
    extents = mesh.bounding_box.extents
    assert result.valid
    assert extents[0] > 10.0
    assert extents[1] > 8.0


def test_generate_composite_examples_writes_metadata_and_stl(tmp_path):
    records = generate_composite_examples(count=5, output_dir=tmp_path / "composite", seed=123)
    assert len(records) == 5
    assert (tmp_path / "composite" / "metadata" / "composite_metadata.csv").exists()
    assert (tmp_path / "composite" / "metadata" / "composite_metadata.jsonl").exists()
    assert len(list((tmp_path / "composite" / "stl").glob("*.stl"))) == 5


def test_generate_composite_examples_append_mode_continues_ids(tmp_path):
    output_dir = tmp_path / "composite"
    first = generate_composite_examples(count=3, output_dir=output_dir, seed=123)
    second = generate_composite_examples(count=2, output_dir=output_dir, seed=123, append=True)
    assert first[-1].id == "composite_000003"
    assert second[0].id == "composite_000004"
    assert len(list((output_dir / "stl").glob("*.stl"))) == 5


def test_rule_recipe_candidates_disambiguate_bridge_and_bar():
    encoder = VocabularyEncoder().fit(
        [
                "horizontal block bridge supported by two balls",
                "single post holding a horizontal bar with round tips",
                "rectangular arch frame",
                "rectangular base supporting two spheres",
                "platform carrying a pair of balls",
                "single pedestal with one sphere on each side",
                "pedestal holding a pair of upright posts",
                "slanted pedestal carrying a cylinder topped by a sphere",
                "square base with a tall center pillar and sphere",
                "paired cylinders holding up a straight beam",
                "square base carrying a pyramid with a sphere on top",
                "three rising rectangular steps",
                "three platform levels supporting a centered pyramid",
                "tiered pedestal topped by a pyramid",
                "three platform levels supporting two pyramids",
                "tiered pedestal topped by a pair of pyramids",
                "tower pedestal with a sphere cap",
                "pedestal base supporting a pyramid and round topper",
                "two round pillars carrying a block bridge",
                "angled base supporting a tall round post and cap sphere",
                "two spheres holding up a straight beam",
                "stacked cubes where the upper one is pushed aside",
                "layered pedestal made from three stacked platforms",
                "block base with pyramid tower",
                "pyramid tower with sphere cap",
                "broad rectangular base with a pyramid on each side",
                "two cylinder posts connected by a top block",
                "three-step pedestal topped by a cylinder and sphere",
                "rectangular base with two pyramids supporting a beam",
                "pair of pyramids carrying a top block",
                "two square supports holding an overhead block",
                "layered block base with a center post and sphere cap",
                "tiered pedestal with tower and round top",
                "stacked steps with cylinder top",
                "tiered base with center pillar",
                "stepped block shape",
                "pedestal block topped by one centered pyramid",
                "two sphere-capped pillars connected by a top beam",
                "two vertical towers with spheres and a beam between them",
                "two capped pillars with beam",
                "twin tower posts joined by a beam",
                "paired round-capped posts carrying an overhead beam",
                "round post frame with a beam across the top",
                "three-step platform rising to matching pyramids",
                "two square supports with round tops and a beam",
                "three platform levels supporting two pyramids and a beam",
                "capped arch frame",
                "block arch with capped posts",
                "two square towers with round caps and beam",
            ]
        )
    bundle = CompositeInferenceBundle(
        model=None,
        encoder=encoder,
        op_id_to_name={},
        recipe_id_to_name={},
        max_prompt_length=12,
        max_ops=5,
        examples=[],
        heldout_examples=[],
        composite_param_feature_order=None,
        composite_param_stats=None,
        composite_structure_feature_order=None,
        composite_structure_stats=None,
    )

    assert "sphere_bridge" in _rule_recipe_candidates(bundle, "horizontal block bridge supported by two balls")
    assert "side_spheres_bar" not in _rule_recipe_candidates(bundle, "horizontal block bridge supported by two balls")
    assert "side_spheres_bar" in _rule_recipe_candidates(bundle, "single post holding a horizontal bar with round tips")
    assert "dual_spheres_base" in _rule_recipe_candidates(bundle, "rectangular base supporting two spheres")
    assert "sphere_on_base" not in _rule_recipe_candidates(bundle, "rectangular base supporting two spheres")
    assert "dual_spheres_base" in _rule_recipe_candidates(bundle, "platform carrying a pair of balls")
    assert "dual_spheres_base" in _rule_recipe_candidates(bundle, "single pedestal with one sphere on each side")
    assert "sphere_on_base" not in _rule_recipe_candidates(bundle, "single pedestal with one sphere on each side")
    assert "arch_posts" in _rule_recipe_candidates(bundle, "rectangular arch frame")
    assert "dual_cylinders" in _rule_recipe_candidates(bundle, "pedestal holding a pair of upright posts")
    assert "ramp_tower" in _rule_recipe_candidates(bundle, "slanted pedestal carrying a cylinder topped by a sphere")
    assert "stacked_tower" in _rule_recipe_candidates(bundle, "square base with a tall center pillar and sphere")
    assert "cylinder_bridge" in _rule_recipe_candidates(bundle, "paired cylinders holding up a straight beam")
    assert "pyramid_tower" in _rule_recipe_candidates(bundle, "square base carrying a pyramid with a sphere on top")
    assert "stepped_platform" in _rule_recipe_candidates(bundle, "three rising rectangular steps")
    assert "stepped_pyramid" in _rule_recipe_candidates(bundle, "three platform levels supporting a centered pyramid")
    assert "pyramid_platform" not in _rule_recipe_candidates(bundle, "three platform levels supporting a centered pyramid")
    assert "stepped_pyramid" in _rule_recipe_candidates(bundle, "tiered pedestal topped by a pyramid")
    assert "stepped_pyramid_pair" in _rule_recipe_candidates(bundle, "three platform levels supporting two pyramids")
    assert "stepped_pyramid" not in _rule_recipe_candidates(bundle, "three platform levels supporting two pyramids")
    assert "stepped_pyramid_pair" in _rule_recipe_candidates(bundle, "tiered pedestal topped by a pair of pyramids")
    assert "stacked_tower" in _rule_recipe_candidates(bundle, "tower pedestal with a sphere cap")
    assert "pyramid_tower" in _rule_recipe_candidates(bundle, "pedestal base supporting a pyramid and round topper")
    assert "cylinder_bridge" in _rule_recipe_candidates(bundle, "two round pillars carrying a block bridge")
    assert "ramp_tower" in _rule_recipe_candidates(bundle, "angled base supporting a tall round post and cap sphere")
    assert "sphere_bridge" in _rule_recipe_candidates(bundle, "two spheres holding up a straight beam")
    assert "offset_blocks" in _rule_recipe_candidates(bundle, "stacked cubes where the upper one is pushed aside")
    assert "stepped_platform" in _rule_recipe_candidates(bundle, "layered pedestal made from three stacked platforms")
    assert "pyramid_tower" in _rule_recipe_candidates(bundle, "block base with pyramid tower")
    assert "pyramid_tower" in _rule_recipe_candidates(bundle, "pyramid tower with sphere cap")
    assert "pyramid_pair" in _rule_recipe_candidates(bundle, "broad rectangular base with a pyramid on each side")
    assert "cylinder_bridge" in _rule_recipe_candidates(bundle, "two cylinder posts connected by a top block")
    assert "arch_posts" not in _rule_recipe_candidates(bundle, "two cylinder posts connected by a top block")
    assert "stepped_tower" in _rule_recipe_candidates(bundle, "three-step pedestal topped by a cylinder and sphere")
    assert "pyramid_bridge" in _rule_recipe_candidates(bundle, "rectangular base with two pyramids supporting a beam")
    assert "pyramid_bridge" in _rule_recipe_candidates(bundle, "pair of pyramids carrying a top block")
    assert "pyramid_pair" not in _rule_recipe_candidates(bundle, "pair of pyramids carrying a top block")
    assert "arch_posts" in _rule_recipe_candidates(bundle, "two square supports holding an overhead block")
    assert "pyramid_bridge" not in _rule_recipe_candidates(bundle, "two square supports holding an overhead block")
    assert "stepped_tower" in _rule_recipe_candidates(bundle, "layered block base with a center post and sphere cap")
    assert "stacked_tower" not in _rule_recipe_candidates(bundle, "layered block base with a center post and sphere cap")
    assert "stepped_tower" in _rule_recipe_candidates(bundle, "tiered pedestal with tower and round top")
    assert "stepped_platform" not in _rule_recipe_candidates(bundle, "tiered pedestal with tower and round top")
    assert "stepped_tower" in _rule_recipe_candidates(bundle, "stacked steps with cylinder top")
    assert "stepped_tower" in _rule_recipe_candidates(bundle, "tiered base with center pillar")
    assert "offset_blocks" in _rule_recipe_candidates(bundle, "stepped block shape")
    assert "stepped_platform" not in _rule_recipe_candidates(bundle, "stepped block shape")
    assert "pyramid_platform" in _rule_recipe_candidates(bundle, "pedestal block topped by one centered pyramid")
    assert "pyramid_bridge" not in _rule_recipe_candidates(bundle, "pedestal block topped by one centered pyramid")
    assert "tower_bridge" in _rule_recipe_candidates(bundle, "two sphere-capped pillars connected by a top beam")
    assert "cylinder_bridge" not in _rule_recipe_candidates(bundle, "two sphere-capped pillars connected by a top beam")
    assert "tower_bridge" in _rule_recipe_candidates(bundle, "two vertical towers with spheres and a beam between them")
    assert "tower_bridge" in _rule_recipe_candidates(bundle, "two capped pillars with beam")
    assert "arch_posts" not in _rule_recipe_candidates(bundle, "two capped pillars with beam")
    assert "tower_bridge" in _rule_recipe_candidates(bundle, "twin tower posts joined by a beam")
    assert "arch_posts" not in _rule_recipe_candidates(bundle, "twin tower posts joined by a beam")
    assert "tower_bridge" in _rule_recipe_candidates(bundle, "paired round-capped posts carrying an overhead beam")
    assert "cylinder_bridge" not in _rule_recipe_candidates(bundle, "paired round-capped posts carrying an overhead beam")
    assert "cylinder_bridge" in _rule_recipe_candidates(bundle, "round post frame with a beam across the top")
    assert "stepped_pyramid_pair" in _rule_recipe_candidates(bundle, "three-step platform rising to matching pyramids")
    assert "stepped_pyramid" not in _rule_recipe_candidates(bundle, "three-step platform rising to matching pyramids")
    assert "capped_arch_posts" in _rule_recipe_candidates(bundle, "two square supports with round tops and a beam")
    assert "stepped_pyramid_bridge" in _rule_recipe_candidates(bundle, "three platform levels supporting two pyramids and a beam")
    assert "capped_arch_posts" in _rule_recipe_candidates(bundle, "capped arch frame")
    assert "capped_arch_posts" in _rule_recipe_candidates(bundle, "block arch with capped posts")
    assert "capped_arch_posts" in _rule_recipe_candidates(bundle, "two square towers with round caps and beam")


def test_stabilize_recipe_operations_preserves_composite_structure():
    sphere_on_base_ops = [
        {"op": "add_cube", "params": {"width": 20.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "scale", "params": {"sx": 2.0, "sy": 0.4, "sz": 2.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "add_sphere", "params": {"radius": 8.0}, "transform": {"x": 5.0, "y": 7.0, "z": 3.0}},
    ]
    bridge_ops = [
        {"op": "add_sphere", "params": {"radius": 7.0}, "transform": {"x": -10.0, "y": 8.0, "z": 0.0}},
        {"op": "add_sphere", "params": {"radius": 7.5}, "transform": {"x": 10.0, "y": 8.0, "z": 0.0}},
        {"op": "add_cube", "params": {"width": 14.0}, "transform": {"x": 0.0, "y": 10.0, "z": 0.0}},
        {"op": "scale", "params": {"sx": 2.0, "sy": 0.3, "sz": 0.6}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
    ]
    side_bar_ops = [
        {"op": "add_rectangular_prism", "params": {"width": 18.0, "height": 3.0, "depth": 5.0}, "transform": {"x": 2.0, "y": 16.0, "z": 4.0}},
        {"op": "add_sphere", "params": {"radius": 4.0}, "transform": {"x": -8.0, "y": 12.0, "z": 4.0}},
        {"op": "add_sphere", "params": {"radius": 4.0}, "transform": {"x": 11.0, "y": 11.5, "z": 4.0}},
        {"op": "add_rectangular_prism", "params": {"width": 4.5, "height": 15.0, "depth": 4.5}, "transform": {"x": -3.0, "y": 7.0, "z": 4.0}},
    ]
    legacy_side_bar_ops = [
        {"op": "add_rectangular_prism", "params": {"width": 5.0, "height": 14.0, "depth": 5.0}, "transform": {"x": -2.0, "y": 6.5, "z": 2.0}},
        {"op": "add_sphere", "params": {"radius": 4.0}, "transform": {"x": -7.0, "y": 9.0, "z": 2.0}},
        {"op": "add_sphere", "params": {"radius": 4.0}, "transform": {"x": 8.0, "y": 10.0, "z": 2.0}},
        {"op": "add_cube", "params": {"width": 12.0}, "transform": {"x": 1.0, "y": 10.0, "z": 2.0}},
        {"op": "scale", "params": {"sx": 2.1, "sy": 0.24, "sz": 0.5}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
    ]
    stepped_pair_ops = [
        {"op": "add_rectangular_prism", "params": {"width": 40.0, "height": 6.0, "depth": 24.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "add_rectangular_prism", "params": {"width": 28.0, "height": 6.0, "depth": 18.0}, "transform": {"x": 1.0, "y": 3.0, "z": 0.0}},
        {"op": "add_rectangular_prism", "params": {"width": 20.0, "height": 5.0, "depth": 12.0}, "transform": {"x": -1.0, "y": 8.0, "z": 0.0}},
        {"op": "add_pyramid", "params": {"width": 8.0, "depth": 8.0, "height": 10.0}, "transform": {"x": -2.0, "y": 12.0, "z": 0.0}},
        {"op": "add_pyramid", "params": {"width": 8.0, "depth": 8.0, "height": 10.0}, "transform": {"x": 2.0, "y": 12.0, "z": 0.0}},
    ]
    stepped_bridge_ops = [
        {"op": "add_rectangular_prism", "params": {"width": 40.0, "height": 6.0, "depth": 24.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "add_rectangular_prism", "params": {"width": 28.0, "height": 6.0, "depth": 18.0}, "transform": {"x": 1.0, "y": 3.0, "z": 0.0}},
        {"op": "add_rectangular_prism", "params": {"width": 20.0, "height": 5.0, "depth": 12.0}, "transform": {"x": -1.0, "y": 8.0, "z": 0.0}},
        {"op": "add_pyramid", "params": {"width": 8.0, "depth": 8.0, "height": 10.0}, "transform": {"x": -2.0, "y": 12.0, "z": 0.0}},
        {"op": "add_pyramid", "params": {"width": 8.0, "depth": 8.0, "height": 10.0}, "transform": {"x": 2.0, "y": 12.0, "z": 0.0}},
        {"op": "add_cube", "params": {"width": 12.0}, "transform": {"x": 0.0, "y": 14.0, "z": 0.0}},
        {"op": "scale", "params": {"sx": 2.2, "sy": 0.35, "sz": 0.7}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
    ]

    stabilized_base = _stabilize_recipe_operations("sphere_on_base", sphere_on_base_ops)
    stabilized_bridge = _stabilize_recipe_operations("sphere_bridge", bridge_ops)
    stabilized_side_bar = _stabilize_recipe_operations("side_spheres_bar", side_bar_ops)
    stabilized_legacy_side_bar = _stabilize_recipe_operations("side_spheres_bar", legacy_side_bar_ops)
    stabilized_stepped_pair = _stabilize_recipe_operations("stepped_pyramid_pair", stepped_pair_ops)
    stabilized_stepped_bridge = _stabilize_recipe_operations("stepped_pyramid_bridge", stepped_bridge_ops)

    def summarize(operations: list[dict]) -> list[dict]:
        return [
            {
                "op": component["op"],
                "centroid": [round(float(value), 4) for value in component["mesh"].centroid.tolist()],
                "extents": [round(float(value), 4) for value in component["mesh"].bounding_box.extents.tolist()],
                "bounds": [[round(float(value), 4) for value in row] for row in component["mesh"].bounds.tolist()],
            }
            for component in build_composite_components(operations)
        ]

    base_ok, _ = STRUCTURE_CHECKS["sphere_on_base"](summarize(stabilized_base))
    bridge_ok, _ = STRUCTURE_CHECKS["sphere_bridge"](summarize(stabilized_bridge))
    side_bar_ok, _ = STRUCTURE_CHECKS["side_spheres_bar"](summarize(stabilized_side_bar))
    legacy_side_bar_ok, _ = STRUCTURE_CHECKS["side_spheres_bar"](summarize(stabilized_legacy_side_bar))
    stepped_pair_ok, _ = STRUCTURE_CHECKS["stepped_pyramid_pair"](summarize(stabilized_stepped_pair))
    stepped_bridge_ok, _ = STRUCTURE_CHECKS["stepped_pyramid_bridge"](summarize(stabilized_stepped_bridge))

    assert base_ok
    assert bridge_ok
    assert side_bar_ok
    assert legacy_side_bar_ok
    assert stepped_pair_ok
    assert stepped_bridge_ok


def test_apply_predicted_layout_anchor_preserves_structure_and_anchor_shift():
    predicted_bridge = [
        {"op": "add_sphere", "params": {"radius": 7.0}, "transform": {"x": -12.0, "y": 9.0, "z": 5.0}},
        {"op": "add_sphere", "params": {"radius": 7.5}, "transform": {"x": 14.0, "y": 10.0, "z": 5.0}},
        {"op": "add_cube", "params": {"width": 14.0}, "transform": {"x": 2.0, "y": 20.0, "z": 5.0}},
        {"op": "scale", "params": {"sx": 2.0, "sy": 0.3, "sz": 0.6}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
    ]

    stabilized_bridge = _stabilize_recipe_operations("sphere_bridge", predicted_bridge)
    anchored_bridge = _apply_predicted_layout_anchor("sphere_bridge", predicted_bridge, stabilized_bridge)

    def summarize(operations: list[dict]) -> list[dict]:
        return [
            {
                "op": component["op"],
                "centroid": [round(float(value), 4) for value in component["mesh"].centroid.tolist()],
                "extents": [round(float(value), 4) for value in component["mesh"].bounding_box.extents.tolist()],
                "bounds": [[round(float(value), 4) for value in row] for row in component["mesh"].bounds.tolist()],
            }
            for component in build_composite_components(operations)
        ]

    anchored_ok, _ = STRUCTURE_CHECKS["sphere_bridge"](summarize(anchored_bridge))
    anchored_positions = [operation["transform"] for operation in anchored_bridge if operation["op"].startswith("add_")]

    assert anchored_ok
    assert round(sum(position["z"] for position in anchored_positions) / len(anchored_positions), 3) == 5.0
    assert round(min(position["y"] for position in anchored_positions), 3) == 9.0
