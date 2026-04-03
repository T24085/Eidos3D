from __future__ import annotations

from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import apply_prompt_semantics, clamp_params, rebuild_primitive_from_vector


def test_primitive_builder_clamps_and_rebuilds():
    vector = [0.0, -20.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0]
    result = rebuild_primitive_from_vector("cylinder", vector)
    assert result.params["radius"] > 0
    assert result.params["height"] > 0
    assert validate_mesh(result.mesh).valid


def test_clamp_params_handles_invalid_torus_radii():
    params = clamp_params("torus", {"outer_radius": 5.0, "inner_radius": 7.0})
    assert params["outer_radius"] > params["inner_radius"]


def test_prompt_semantics_adjust_short_wide_cylinder():
    adjusted = apply_prompt_semantics(
        "cylinder",
        {"radius": 10.0, "height": 40.0},
        "short wide cylinder",
    )
    assert adjusted["radius"] > 10.0
    assert adjusted["height"] < 40.0
    assert adjusted["height"] <= adjusted["radius"] * 1.2
