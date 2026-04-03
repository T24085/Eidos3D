from __future__ import annotations

import torch

from src.inference.pipeline import run_prompt_inference
from src.models.primitive_param_net import PrimitiveParamNet
from src.preprocessing.text_encoder import LEXICAL_FEATURE_TOKENS


def test_prompt_inference_exports_stl(tmp_path):
    artifact = {
        "vocab": {
            "token_to_id": {"<pad>": 0, "<unk>": 1, "cube": 2},
            "lexical_feature_tokens": LEXICAL_FEATURE_TOKENS,
        },
        "max_length": 4,
        "lexical_feature_dim": len(LEXICAL_FEATURE_TOKENS),
        "normalization": {
            "method": "minmax",
            "param_order": ["width", "height", "depth", "radius", "inner_radius", "outer_radius", "thickness", "top_radius"],
            "minimums": [0.0] * 8,
            "maximums": [10.0] * 8,
        },
    }
    artifact_path = tmp_path / "artifact.pt"
    torch.save(artifact, artifact_path)

    model = PrimitiveParamNet(vocab_size=3, embedding_dim=8, hidden_size=16, lexical_feature_dim=len(LEXICAL_FEATURE_TOKENS))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.shape_head.bias[0] = 10.0
        model.param_head.bias[0] = 0.5
        model.param_head.bias[1] = 0.5
        model.param_head.bias[2] = 0.5

    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                "vocab_size": 3,
                "embedding_dim": 8,
                "hidden_size": 16,
                "lexical_feature_dim": len(LEXICAL_FEATURE_TOKENS),
            },
        },
        checkpoint_path,
    )

    prediction = run_prompt_inference(
        "cube",
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=artifact_path,
        output_dir=tmp_path / "generated",
        render_preview=False,
    )
    assert prediction.shape_type == "cube"
    assert prediction.valid_mesh
    assert (tmp_path / "generated").exists()
    assert len(list((tmp_path / "generated").glob("*.stl"))) == 1
