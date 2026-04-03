"""Project-wide constants and simple lookup tables."""

from __future__ import annotations

SHARED_PARAM_ORDER = [
    "width",
    "height",
    "depth",
    "radius",
    "inner_radius",
    "outer_radius",
    "thickness",
    "top_radius",
]

SHAPE_TYPES = [
    "cube",
    "rectangular_prism",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "pyramid",
    "wedge",
]

SHAPE_TYPE_TO_INDEX = {shape_type: index for index, shape_type in enumerate(SHAPE_TYPES)}
INDEX_TO_SHAPE_TYPE = {index: shape_type for shape_type, index in SHAPE_TYPE_TO_INDEX.items()}

SHAPE_PARAM_MAP = {
    "cube": ["width"],
    "rectangular_prism": ["width", "height", "depth"],
    "cylinder": ["radius", "height"],
    "cone": ["radius", "height"],
    "sphere": ["radius"],
    "torus": ["outer_radius", "inner_radius"],
    "pyramid": ["width", "depth", "height"],
    "wedge": ["width", "depth", "height"],
}

DEFAULT_PARAM_RANGES = {
    "width": (5.0, 60.0),
    "height": (5.0, 80.0),
    "depth": (5.0, 60.0),
    "radius": (3.0, 30.0),
    "inner_radius": (2.0, 20.0),
    "outer_radius": (5.0, 30.0),
    "thickness": (1.0, 10.0),
    "top_radius": (1.0, 20.0),
}

DEFAULT_PREVIEW_FILENAME = "preview.png"


def build_param_mask(shape_type: str) -> list[int]:
    """Return a binary mask aligned with SHARED_PARAM_ORDER."""

    used_params = set(SHAPE_PARAM_MAP[shape_type])
    return [1 if name in used_params else 0 for name in SHARED_PARAM_ORDER]
