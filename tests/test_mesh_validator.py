from __future__ import annotations

import numpy as np
import trimesh

from src.geometry.mesh_validator import validate_mesh


def test_mesh_validator_accepts_valid_mesh():
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    result = validate_mesh(mesh)
    assert result.valid


def test_mesh_validator_rejects_invalid_mesh():
    mesh = trimesh.Trimesh(vertices=np.array([[np.nan, 0.0, 0.0]]), faces=np.array([[0, 0, 0]]), process=False)
    result = validate_mesh(mesh)
    assert not result.valid
