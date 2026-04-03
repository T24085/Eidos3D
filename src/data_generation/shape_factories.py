"""Primitive mesh factory functions."""

from __future__ import annotations

import math

import numpy as np
import trimesh


def _rotate_z_axis_mesh_to_y_up(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    rotation = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])
    mesh = mesh.copy()
    mesh.apply_transform(rotation)
    return mesh


def make_cube(width: float) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=[width, width, width])


def make_rect_prism(width: float, height: float, depth: float) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=[width, height, depth])


def make_cylinder(radius: float, height: float, sections: int = 48) -> trimesh.Trimesh:
    return _rotate_z_axis_mesh_to_y_up(
        trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    )


def make_cone(radius: float, height: float, sections: int = 48) -> trimesh.Trimesh:
    return _rotate_z_axis_mesh_to_y_up(
        trimesh.creation.cone(radius=radius, height=height, sections=sections)
    )


def make_sphere(radius: float, subdivisions: int = 3) -> trimesh.Trimesh:
    return trimesh.creation.icosphere(radius=radius, subdivisions=subdivisions)


def make_torus(outer_radius: float, inner_radius: float, major_sections: int = 40, minor_sections: int = 24) -> trimesh.Trimesh:
    angles_major = np.linspace(0.0, 2.0 * math.pi, num=major_sections, endpoint=False)
    angles_minor = np.linspace(0.0, 2.0 * math.pi, num=minor_sections, endpoint=False)

    vertices: list[list[float]] = []
    for theta in angles_major:
        center_x = outer_radius * math.cos(theta)
        center_y = outer_radius * math.sin(theta)
        for phi in angles_minor:
            radial = outer_radius + inner_radius * math.cos(phi)
            x = radial * math.cos(theta)
            y = radial * math.sin(theta)
            z = inner_radius * math.sin(phi)
            vertices.append([x, y, z])

    faces: list[list[int]] = []
    for i in range(major_sections):
        next_i = (i + 1) % major_sections
        for j in range(minor_sections):
            next_j = (j + 1) % minor_sections
            a = i * minor_sections + j
            b = next_i * minor_sections + j
            c = next_i * minor_sections + next_j
            d = i * minor_sections + next_j
            faces.append([a, b, c])
            faces.append([a, c, d])

    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
    mesh.remove_unreferenced_vertices()
    return mesh


def make_pyramid(width: float, depth: float, height: float) -> trimesh.Trimesh:
    half_width = width / 2.0
    half_depth = depth / 2.0
    vertices = np.array(
        [
            [-half_width, -height / 2.0, -half_depth],
            [half_width, -height / 2.0, -half_depth],
            [half_width, -height / 2.0, half_depth],
            [-half_width, -height / 2.0, half_depth],
            [0.0, height / 2.0, 0.0],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ]
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def make_wedge(width: float, depth: float, height: float) -> trimesh.Trimesh:
    half_width = width / 2.0
    half_depth = depth / 2.0
    vertices = np.array(
        [
            [-half_width, -height / 2.0, -half_depth],
            [half_width, -height / 2.0, -half_depth],
            [half_width, -height / 2.0, half_depth],
            [-half_width, -height / 2.0, half_depth],
            [-half_width, height / 2.0, -half_depth],
            [half_width, height / 2.0, -half_depth],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 5],
            [2, 3, 4],
            [2, 4, 5],
            [3, 0, 4],
        ]
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
