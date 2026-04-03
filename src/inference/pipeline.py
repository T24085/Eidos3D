"""Inference helpers for prompt-to-STL generation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.data_generation.preview_renderer import render_mesh_preview
from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import rebuild_primitive_from_vector
from src.geometry.stl_exporter import export_mesh_to_stl
from src.models.primitive_param_net import PrimitiveParamNet
from src.preprocessing.param_normalizer import ParamNormalizer
from src.preprocessing.text_encoder import VocabularyEncoder
from src.schemas.prediction_schema import PrimitivePrediction
from src.utils.constants import INDEX_TO_SHAPE_TYPE
from src.utils.file_utils import ensure_directory, write_json


@dataclass
class InferenceBundle:
    model: PrimitiveParamNet
    encoder: VocabularyEncoder
    normalizer: ParamNormalizer
    max_length: int


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "prediction"


def load_inference_bundle(
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
) -> InferenceBundle:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    artifact = torch.load(dataset_artifact_path, map_location="cpu")

    model = PrimitiveParamNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    encoder = VocabularyEncoder.from_dict(artifact["vocab"])
    normalizer = ParamNormalizer.from_artifact(artifact["normalization"])
    return InferenceBundle(
        model=model,
        encoder=encoder,
        normalizer=normalizer,
        max_length=int(artifact["max_length"]),
    )


def predict_prompt(bundle: InferenceBundle, prompt: str) -> PrimitivePrediction:
    token_ids = bundle.encoder.encode(prompt, max_length=bundle.max_length)
    lexical_features = bundle.encoder.encode_lexical_features(prompt)
    token_tensor = torch.tensor([token_ids], dtype=torch.long)
    lexical_tensor = torch.tensor([lexical_features], dtype=torch.float32)

    with torch.no_grad():
        outputs = bundle.model(token_tensor, lexical_features=lexical_tensor)
        shape_index = int(outputs["shape_logits"].argmax(dim=1).item())
        normalized_params = outputs["param_vector_pred"].squeeze(0).numpy()

    decoded_vector = bundle.normalizer.inverse_transform(np.asarray([normalized_params], dtype=np.float32))[0]
    shape_type = INDEX_TO_SHAPE_TYPE[shape_index]
    rebuilt = rebuild_primitive_from_vector(shape_type, decoded_vector.tolist(), prompt=prompt)
    validation = validate_mesh(rebuilt.mesh)
    return PrimitivePrediction(
        shape_type=shape_type,
        shape_index=shape_index,
        param_vector=decoded_vector.tolist(),
        decoded_params=rebuilt.params,
        valid_mesh=validation.valid,
        stl_path=None,
        preview_path=None,
    )


def run_prompt_inference(
    prompt: str,
    *,
    checkpoint_path: str | Path,
    dataset_artifact_path: str | Path,
    output_dir: str | Path,
    render_preview: bool = True,
) -> PrimitivePrediction:
    bundle = load_inference_bundle(
        checkpoint_path=checkpoint_path,
        dataset_artifact_path=dataset_artifact_path,
    )
    prediction = predict_prompt(bundle, prompt)

    output_root = ensure_directory(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{_slugify(prompt)}_{timestamp}"
    rebuilt = rebuild_primitive_from_vector(prediction.shape_type, prediction.param_vector, prompt=prompt)
    stl_path = export_mesh_to_stl(rebuilt.mesh, output_root / f"{stem}.stl")
    preview_path = None
    if render_preview:
        preview_path = render_mesh_preview(rebuilt.mesh, output_root / f"{stem}.png", title=prompt)

    prediction = PrimitivePrediction(
        shape_type=prediction.shape_type,
        shape_index=prediction.shape_index,
        param_vector=prediction.param_vector,
        decoded_params=rebuilt.params,
        valid_mesh=prediction.valid_mesh,
        stl_path=Path(stl_path).as_posix(),
        preview_path=Path(preview_path).as_posix() if preview_path else None,
    )
    write_json(Path("outputs/predictions") / f"{stem}.json", prediction.model_dump())
    return prediction
