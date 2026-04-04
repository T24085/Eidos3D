"""Schemas for model predictions and decoded outputs."""

from __future__ import annotations

from pydantic import BaseModel


class PrimitivePrediction(BaseModel):
    shape_type: str
    shape_index: int
    param_vector: list[float]
    decoded_params: dict[str, float]
    valid_mesh: bool
    stl_path: str | None = None
    preview_path: str | None = None


class CompositePrediction(BaseModel):
    prompt: str
    predicted_ops: list[str]
    predicted_recipe_name: str | None = None
    predicted_structure_targets: dict[str, float] | None = None
    template_sample_id: str
    template_recipe_name: str
    template_prompt: str
    operation_count: int
    valid_mesh: bool
    reconstruction_mode: str = "template_fallback"
    used_template_fallback: bool = True
    stl_path: str | None = None
    preview_path: str | None = None
