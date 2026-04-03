"""STL export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import trimesh

from src.utils.file_utils import ensure_directory, write_json


def export_mesh_to_stl(mesh: trimesh.Trimesh, output_path: str | Path, metadata: dict[str, Any] | None = None) -> str:
    target = Path(output_path)
    ensure_directory(target.parent)
    mesh.export(target)
    if metadata is not None:
        write_json(target.with_suffix(".json"), metadata)
    return target.as_posix()
