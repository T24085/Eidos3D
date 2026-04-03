from __future__ import annotations

import torch

from src.data_generation.generate_composite_shapes import generate_composite_examples
from src.models.composite_sequence_net import CompositeSequenceNet
from src.preprocessing.build_composite_dataset import build_composite_dataset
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
    )
    token_ids = torch.tensor(artifact["train"]["token_ids"][:2], dtype=torch.long)
    lexical_features = torch.tensor(artifact["train"]["lexical_features"][:2], dtype=torch.float32)
    sequence_logits, param_vector = model(token_ids, lexical_features=lexical_features)
    assert sequence_logits.shape[0] == token_ids.shape[0]
    assert sequence_logits.shape[1] == artifact["max_ops"]
    assert sequence_logits.shape[2] == len(artifact["op_vocab"])
    assert param_vector.shape[0] == token_ids.shape[0]
    assert param_vector.shape[1] == artifact["max_ops"]
    assert param_vector.shape[2] == len(artifact["composite_param_feature_order"])


def test_evaluate_composite_dataset_outputs_report(tmp_path):
    generate_composite_examples(count=6, output_dir=tmp_path / "composite", seed=321)
    report = evaluate_composite_dataset(
        metadata_csv_path=tmp_path / "composite" / "metadata" / "composite_metadata.csv",
        output_json_path=tmp_path / "report" / "composite_dataset_report.json",
    )
    assert report["sample_count"] == 6
    assert report["valid_rebuild_rate"] == 1.0
    assert (tmp_path / "report" / "composite_dataset_report.md").exists()
