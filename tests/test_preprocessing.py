from __future__ import annotations

import torch

from src.data_generation.generate_primitives import generate_dataset
from src.models.losses import combined_loss
from src.models.primitive_param_net import PrimitiveParamNet
from src.preprocessing.build_dataset import build_processed_dataset
from src.preprocessing.param_normalizer import ParamNormalizer


def test_build_processed_dataset_and_model_forward(tmp_path):
    config = {
        "seed": 123,
        "render_previews": False,
        "directories": {
            "metadata_dir": (tmp_path / "metadata").as_posix(),
            "stl_dir": (tmp_path / "stl").as_posix(),
            "preview_dir": (tmp_path / "previews").as_posix(),
        },
        "shape_probabilities": {
            "cube": 0.5,
            "rectangular_prism": 0.5,
            "cylinder": 0.0,
            "cone": 0.0,
            "sphere": 0.0,
            "torus": 0.0,
            "pyramid": 0.0,
            "wedge": 0.0,
        },
        "parameter_ranges": {
            "width": [5.0, 10.0],
            "height": [5.0, 10.0],
            "depth": [5.0, 10.0],
            "radius": [3.0, 5.0],
            "inner_radius": [2.0, 3.0],
            "outer_radius": [4.0, 5.0],
            "thickness": [1.0, 2.0],
            "top_radius": [1.0, 2.0],
        },
    }
    generate_dataset(count=6, config=config)
    artifact = build_processed_dataset(
        metadata_path=tmp_path / "metadata" / "primitive_metadata.csv",
        output_path=tmp_path / "processed" / "primitive_dataset.pt",
        train_split=0.67,
        seed=123,
        max_length=6,
    )

    assert "train" in artifact
    assert "val" in artifact
    assert artifact["normalization"]["method"] == "minmax"

    model = PrimitiveParamNet(
        vocab_size=len(artifact["vocab"]["token_to_id"]),
        embedding_dim=16,
        hidden_size=32,
        lexical_feature_dim=int(artifact["lexical_feature_dim"]),
    )
    token_ids = torch.tensor(artifact["train"]["token_ids"][:2], dtype=torch.long)
    lexical_features = torch.tensor(artifact["train"]["lexical_features"][:2], dtype=torch.float32)
    outputs = model(token_ids, lexical_features=lexical_features)
    assert outputs["shape_logits"].shape[0] == token_ids.shape[0]
    assert outputs["param_vector_pred"].shape[1] == 8

    losses = combined_loss(
        outputs["shape_logits"],
        torch.tensor(artifact["train"]["shape_indices"][:2], dtype=torch.long),
        outputs["param_vector_pred"],
        torch.tensor(artifact["train"]["param_vectors"][:2], dtype=torch.float32),
        torch.tensor(artifact["train"]["param_masks"][:2], dtype=torch.float32),
    )
    assert losses["total"].item() >= 0.0


def test_param_normalizer_is_reversible():
    normalizer = ParamNormalizer().fit(torch.tensor([[0.0, 2.0], [10.0, 6.0]], dtype=torch.float32).numpy())
    transformed = normalizer.transform(torch.tensor([[5.0, 4.0]], dtype=torch.float32).numpy())
    restored = normalizer.inverse_transform(transformed)
    assert restored[0][0] == 5.0
    assert restored[0][1] == 4.0
