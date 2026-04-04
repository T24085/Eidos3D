from __future__ import annotations

import json

import torch

from src.data_generation.generate_composite_shapes import generate_composite_examples
from src.models.composite_sequence_net import CompositeSequenceNet
from src.preprocessing.build_composite_dataset import build_composite_dataset
from src.training.analyze_composite_failures import analyze_composite_failures
from src.training.evaluate_composite_dataset import evaluate_composite_dataset


def test_build_composite_dataset_and_model_forward(tmp_path):
    generate_composite_examples(count=8, output_dir=tmp_path / "composite", seed=123)
    artifact = build_composite_dataset(
        metadata_csv_path=tmp_path / "composite" / "metadata" / "composite_metadata.csv",
        output_path=tmp_path / "composite" / "processed" / "composite_dataset.pt",
        train_split=0.75,
        seed=123,
        max_ops=5,
    )
    assert "train" in artifact
    assert "val" in artifact
    assert "param_vectors" in artifact["train"]
    assert "param_masks" in artifact["train"]
    assert "structure_vectors" in artifact["train"]
    assert "structure_masks" in artifact["train"]
    assert "lexical_features" in artifact["train"]
    assert len(artifact["train"]["prompts"]) > int(artifact["train"]["base_sample_count"])
    model = CompositeSequenceNet(
        vocab_size=len(artifact["text_vocab"]["token_to_id"]),
        op_vocab_size=len(artifact["op_vocab"]),
        max_ops=artifact["max_ops"],
        param_dim=len(artifact["composite_param_feature_order"]),
        embedding_dim=16,
        hidden_size=32,
        lexical_feature_dim=int(artifact["lexical_feature_dim"]),
        recipe_vocab_size=len(artifact["recipe_vocab"]),
        structure_dim=len(artifact["composite_structure_feature_order"]),
    )
    token_ids = torch.tensor(artifact["train"]["token_ids"][:2], dtype=torch.long)
    lexical_features = torch.tensor(artifact["train"]["lexical_features"][:2], dtype=torch.float32)
    recipe_indices = torch.tensor(artifact["train"]["recipe_indices"][:2], dtype=torch.long)
    sequence_logits, param_vector, recipe_logits, structure_vector = model(
        token_ids,
        lexical_features=lexical_features,
        recipe_indices=recipe_indices,
    )
    assert sequence_logits.shape[0] == token_ids.shape[0]
    assert sequence_logits.shape[1] == artifact["max_ops"]
    assert sequence_logits.shape[2] == len(artifact["op_vocab"])
    assert param_vector.shape[0] == token_ids.shape[0]
    assert param_vector.shape[1] == artifact["max_ops"]
    assert param_vector.shape[2] == len(artifact["composite_param_feature_order"])
    assert recipe_logits.shape == (token_ids.shape[0], len(artifact["recipe_vocab"]))
    assert structure_vector.shape == (token_ids.shape[0], len(artifact["composite_structure_feature_order"]))
    assert "layout_variant" in artifact["examples"][0]
    assert "structure_vector" in artifact["examples"][0]


def test_evaluate_composite_dataset_outputs_report(tmp_path):
    generate_composite_examples(count=6, output_dir=tmp_path / "composite", seed=321)
    report = evaluate_composite_dataset(
        metadata_csv_path=tmp_path / "composite" / "metadata" / "composite_metadata.csv",
        output_json_path=tmp_path / "report" / "composite_dataset_report.json",
    )
    assert report["sample_count"] == 6
    assert report["valid_rebuild_rate"] == 1.0
    assert "layout_variant_counts" in report
    assert (tmp_path / "report" / "composite_dataset_report.md").exists()


def test_generate_composite_examples_respects_layout_variant_weights(tmp_path):
    records = generate_composite_examples(
        count=4,
        output_dir=tmp_path / "composite",
        seed=222,
        layout_variant_weights={
            "canonical": 0.0,
            "left_shifted": 1.0,
            "right_shifted": 0.0,
            "front_shifted": 0.0,
            "rear_shifted": 0.0,
            "wide_span": 0.0,
            "narrow_span": 0.0,
        },
    )
    assert len(records) == 4
    assert all(record.layout_variant == "left_shifted" for record in records)


def test_generate_composite_examples_respects_recipe_weights(tmp_path):
    records = generate_composite_examples(
        count=4,
        output_dir=tmp_path / "composite",
        seed=333,
        recipe_weights={
            "sphere_bridge": 1.0,
            "stacked_tower": 0.0,
            "dual_cylinders": 0.0,
            "sphere_on_base": 0.0,
            "dual_spheres_base": 0.0,
            "offset_blocks": 0.0,
            "arch_posts": 0.0,
            "ramp_tower": 0.0,
            "pyramid_platform": 0.0,
            "side_spheres_bar": 0.0,
            "stepped_platform": 0.0,
            "stepped_pyramid": 0.0,
            "stepped_pyramid_pair": 0.0,
            "pyramid_pair": 0.0,
            "cylinder_bridge": 0.0,
            "pyramid_tower": 0.0,
            "stepped_tower": 0.0,
            "pyramid_bridge": 0.0,
            "tower_bridge": 0.0,
            "capped_arch_posts": 0.0,
            "stepped_pyramid_bridge": 0.0,
        },
    )
    assert len(records) == 4
    assert all(record.recipe_name == "sphere_bridge" for record in records)


def test_analyze_composite_failures_outputs_summary(tmp_path):
    metadata_dir = tmp_path / "composite"
    records = generate_composite_examples(
        count=8,
        output_dir=metadata_dir,
        seed=777,
        heldout_probability=1.0,
    )
    heldout_record = records[0]
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "prompt": heldout_record.prompt,
                        "expected_recipe": heldout_record.recipe_name,
                        "predicted_recipe": "offset_blocks",
                        "structure_reasons": ["expected at least 3 additive components"],
                        "passed": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    summary = analyze_composite_failures(
        report_json_path=report_path,
        metadata_csv_path=metadata_dir / "metadata" / "composite_metadata.csv",
        output_json_path=tmp_path / "summary" / "composite_failure_summary.json",
    )
    assert summary["total_failures"] == 1
    assert any("->" in key for key in summary["by_expected_to_predicted"])
