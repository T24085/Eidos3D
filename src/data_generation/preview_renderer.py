"""Preview rendering for generated meshes."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh

from src.utils.file_utils import ensure_directory


def render_mesh_preview(mesh: trimesh.Trimesh, output_path: str | Path, title: str | None = None) -> str:
    path = Path(output_path)
    ensure_directory(path.parent)

    figure = plt.figure(figsize=(4, 4))
    axis = figure.add_subplot(111, projection="3d")

    vertices = mesh.vertices
    triangles = mesh.faces
    poly = Poly3DCollection(vertices[triangles], alpha=0.9, linewidths=0.2)
    poly.set_facecolor("#7aa6c2")
    poly.set_edgecolor("#2f4554")
    axis.add_collection3d(poly)

    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    extent = max((bounds[1] - bounds[0]).max(), 1.0)
    axis.set_xlim(center[0] - extent / 2.0, center[0] + extent / 2.0)
    axis.set_ylim(center[1] - extent / 2.0, center[1] + extent / 2.0)
    axis.set_zlim(center[2] - extent / 2.0, center[2] + extent / 2.0)
    axis.view_init(elev=22, azim=35)
    axis.set_axis_off()
    if title:
        axis.set_title(title)

    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight", transparent=False)
    plt.close(figure)
    return path.as_posix()
