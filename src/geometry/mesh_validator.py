"""Mesh validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(slots=True)
class MeshValidationResult:
    valid: bool
    reasons: list[str]


def validate_mesh(
    mesh: trimesh.Trimesh | None,
    *,
    require_watertight: bool = False,
    max_triangles: int = 20000,
    max_extent: float = 150.0,
) -> MeshValidationResult:
    reasons: list[str] = []

    if mesh is None:
        return MeshValidationResult(valid=False, reasons=["mesh is None"])
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        reasons.append("mesh has no vertices or faces")
    if not np.isfinite(mesh.vertices).all():
        reasons.append("mesh contains NaN or inf")
    if mesh.faces.shape[0] > max_triangles:
        reasons.append("mesh triangle count exceeds limit")
    extents = mesh.bounding_box.extents
    if np.any(extents <= 0):
        reasons.append("mesh extents must be positive")
    if float(np.max(extents)) > max_extent:
        reasons.append("mesh extent exceeds configured maximum")
    if require_watertight and not mesh.is_watertight:
        reasons.append("mesh is not watertight")

    return MeshValidationResult(valid=not reasons, reasons=reasons)
