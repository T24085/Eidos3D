from __future__ import annotations

import torch

from src.inference.composite_pipeline import run_composite_prompt_inference
from src.models.composite_sequence_net import CompositeSequenceNet
from src.preprocessing.composite_param_codec import (
    COMPOSITE_PARAM_FEATURE_ORDER,
    build_composite_param_stats,
    encode_composite_operations,
)
from src.preprocessing.text_encoder import VocabularyEncoder


def test_composite_prompt_inference_exports_stl(tmp_path):
    encoder = VocabularyEncoder().fit(["tower with sphere top", "two cylinders on a base"])
    op_vocab = {"<pad>": 0, "add_cube": 1, "scale": 2, "add_cylinder": 3, "add_sphere": 4}
    operations = [
        {"op": "add_cube", "params": {"width": 10.0}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "scale", "params": {"sx": 1.5, "sy": 0.5, "sz": 1.5}, "transform": {"x": 0.0, "y": 0.0, "z": 0.0}},
        {"op": "add_cylinder", "params": {"radius": 4.0, "height": 12.0}, "transform": {"x": 0.0, "y": 8.0, "z": 0.0}},
        {"op": "add_sphere", "params": {"radius": 5.0}, "transform": {"x": 0.0, "y": 19.0, "z": 0.0}},
    ]
    param_stats = build_composite_param_stats([operations], max_ops=4)
    param_vector, param_mask = encode_composite_operations(
        operations,
        max_ops=4,
        stats=param_stats,
        normalize=True,
    )
    artifact = {
        "text_vocab": encoder.to_dict(),
        "op_vocab": op_vocab,
        "max_prompt_length": 10,
        "max_ops": 4,
        "composite_param_feature_order": COMPOSITE_PARAM_FEATURE_ORDER,
        "composite_param_stats": param_stats,
        "examples": [
            {
                "id": "composite_000001",
                "prompt": "tower with sphere top",
                "recipe_name": "stacked_tower",
                "operations": operations,
                "op_sequence": [1, 2, 3, 4],
                "param_vector": param_vector,
                "param_mask": param_mask,
            }
        ],
    }
    artifact_path = tmp_path / "composite_dataset.pt"
    torch.save(artifact, artifact_path)

    model = CompositeSequenceNet(
        vocab_size=len(encoder.token_to_id),
        op_vocab_size=len(op_vocab),
        max_ops=4,
        param_dim=len(COMPOSITE_PARAM_FEATURE_ORDER),
        embedding_dim=8,
        hidden_size=16,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for step, op_name in enumerate(["add_cube", "scale", "add_cylinder", "add_sphere"]):
            model.sequence_head.bias[step * len(op_vocab) + op_vocab[op_name]] = 10.0
        model.param_head.bias.copy_(torch.tensor(param_vector, dtype=torch.float32))

    checkpoint_path = tmp_path / "composite_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                "vocab_size": len(encoder.token_to_id),
                "op_vocab_size": len(op_vocab),
                "max_ops": 4,
                "param_dim": len(COMPOSITE_PARAM_FEATURE_ORDER),
                "embedding_dim": 8,
                "hidden_size": 16,
            },
        },
        checkpoint_path,
    )

    prediction = run_composite_prompt_inference(
        "tower with sphere top",
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=artifact_path,
        output_dir=tmp_path / "generated",
        render_preview=False,
    )
    assert prediction.template_recipe_name == "stacked_tower"
    assert prediction.template_sample_id == "composite_000001"
    assert prediction.valid_mesh
    assert prediction.reconstruction_mode == "predicted_params"
    assert not prediction.used_template_fallback
    assert len(prediction.predicted_ops) == 4
    assert len(list((tmp_path / "generated").glob("*.stl"))) == 1
