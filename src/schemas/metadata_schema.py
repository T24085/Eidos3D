"""Pydantic schemas for primitive shape metadata."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.utils.constants import SHAPE_TYPES


ShapeLiteral = Literal[
    "cube",
    "rectangular_prism",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "pyramid",
    "wedge",
]


class PrimitiveSampleMetadata(BaseModel):
    id: str
    shape_type: ShapeLiteral
    prompt: str
    prompt_variants: list[str] = Field(default_factory=list)
    params: dict[str, float]
    shared_param_vector: list[float]
    param_mask: list[int]
    stl_path: str
    preview_path: str | None = None
    valid_mesh: bool

    @field_validator("shape_type")
    @classmethod
    def validate_shape_type(cls, value: str) -> str:
        if value not in SHAPE_TYPES:
            raise ValueError(f"Unsupported shape type: {value}")
        return value

    @model_validator(mode="after")
    def validate_vector_lengths(self) -> "PrimitiveSampleMetadata":
        if len(self.shared_param_vector) != len(self.param_mask):
            raise ValueError("shared_param_vector and param_mask must be the same length")
        return self


class PrimitiveTrainingRecord(BaseModel):
    prompt: str
    token_ids: list[int]
    shape_index: int
    param_vector: list[float]
    param_mask: list[int]


class NormalizationArtifact(BaseModel):
    method: str = "minmax"
    param_order: list[str]
    minimums: list[float]
    maximums: list[float]
