"""Schemas for composite operation placeholders."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CompositeTransform(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class CompositeOperation(BaseModel):
    op: str
    params: dict[str, float] = Field(default_factory=dict)
    transform: CompositeTransform = Field(default_factory=CompositeTransform)


class CompositeSampleMetadata(BaseModel):
    id: str
    recipe_name: str
    prompt: str
    prompt_split: str = "train"
    layout_variant: str = "canonical"
    operations: list[CompositeOperation]
    stl_path: str | None = None
    valid_mesh: bool = False
