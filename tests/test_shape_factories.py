from __future__ import annotations

import pytest

from src.data_generation.shape_factories import (
    make_cone,
    make_cube,
    make_cylinder,
    make_pyramid,
    make_rect_prism,
    make_sphere,
    make_torus,
    make_wedge,
)


@pytest.mark.parametrize(
    ("factory", "kwargs", "expected_max_extent"),
    [
        (make_cube, {"width": 10.0}, 10.0),
        (make_rect_prism, {"width": 10.0, "height": 20.0, "depth": 30.0}, 30.0),
        (make_cylinder, {"radius": 5.0, "height": 20.0}, 20.0),
        (make_cone, {"radius": 5.0, "height": 18.0}, 18.0),
        (make_sphere, {"radius": 7.0}, 14.0),
        (make_torus, {"outer_radius": 10.0, "inner_radius": 3.0}, 26.0),
        (make_pyramid, {"width": 8.0, "depth": 6.0, "height": 12.0}, 12.0),
        (make_wedge, {"width": 8.0, "depth": 6.0, "height": 12.0}, 12.0),
    ],
)
def test_shape_factory_returns_mesh(factory, kwargs, expected_max_extent):
    mesh = factory(**kwargs)
    extents = mesh.bounding_box.extents
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert pytest.approx(max(extents), rel=0.2) == expected_max_extent


def test_cylinder_height_uses_y_axis():
    mesh = make_cylinder(radius=5.0, height=20.0)
    extents = mesh.bounding_box.extents
    assert pytest.approx(extents[1], rel=0.1) == 20.0


def test_cone_height_uses_y_axis():
    mesh = make_cone(radius=5.0, height=18.0)
    extents = mesh.bounding_box.extents
    assert pytest.approx(extents[1], rel=0.1) == 18.0
