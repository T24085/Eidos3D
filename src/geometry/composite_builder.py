"""Basic composite builder placeholder."""

from __future__ import annotations

import trimesh

from src.geometry.primitive_builder import build_primitive_mesh


def _apply_translation(mesh: trimesh.Trimesh, transform: dict) -> None:
    mesh.apply_translation(
        [
            float(transform.get("x", 0.0)),
            float(transform.get("y", 0.0)),
            float(transform.get("z", 0.0)),
        ]
    )


def _apply_scale(mesh: trimesh.Trimesh, params: dict) -> None:
    center = mesh.centroid
    if "factor" in params:
        scale = float(params["factor"])
        transform = (
            trimesh.transformations.translation_matrix(center)
            @ trimesh.transformations.scale_matrix(scale)
            @ trimesh.transformations.translation_matrix(-center)
        )
        mesh.apply_transform(transform)
        return
    scale_x = float(params.get("sx", 1.0))
    scale_y = float(params.get("sy", 1.0))
    scale_z = float(params.get("sz", 1.0))
    scale_transform = trimesh.transformations.identity_matrix()
    scale_transform[0, 0] = scale_x
    scale_transform[1, 1] = scale_y
    scale_transform[2, 2] = scale_z
    transform = (
        trimesh.transformations.translation_matrix(center)
        @ scale_transform
        @ trimesh.transformations.translation_matrix(-center)
    )
    mesh.apply_transform(transform)


def build_composite_components(operations: list[dict]) -> list[dict]:
    meshes: list[trimesh.Trimesh] = []
    components: list[dict] = []
    for operation in operations:
        op_name = operation["op"]
        if op_name.startswith("add_"):
            shape_type = op_name.replace("add_", "", 1)
            mesh = build_primitive_mesh(shape_type, operation["params"])
            translation = operation.get("transform", {})
            mesh = mesh.copy()
            _apply_translation(mesh, translation)
            meshes.append(mesh)
            components.append({"op": op_name, "mesh": mesh.copy()})
        elif op_name == "translate" and meshes:
            _apply_translation(meshes[-1], operation.get("transform", {}))
            components[-1]["mesh"] = meshes[-1].copy()
        elif op_name == "scale" and meshes:
            _apply_scale(meshes[-1], operation.get("params", {}))
            components[-1]["mesh"] = meshes[-1].copy()
        elif op_name.startswith("subtract_"):
            raise NotImplementedError("Boolean subtraction is reserved for a later composite phase.")

    if not meshes:
        raise ValueError("No additive operations provided for composite mesh construction")
    return components


def build_composite_mesh(operations: list[dict]) -> trimesh.Trimesh:
    components = build_composite_components(operations)
    meshes = [component["mesh"] for component in components]
    return trimesh.util.concatenate(meshes)
