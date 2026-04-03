from __future__ import annotations

from pathlib import Path

from src.data_generation.generate_primitives import adjective_focus_sample, generate_dataset, generate_prompt_variants


def test_generate_dataset_writes_metadata_and_stl(tmp_path):
    config = {
        "seed": 123,
        "render_previews": False,
        "directories": {
            "metadata_dir": (tmp_path / "metadata").as_posix(),
            "stl_dir": (tmp_path / "stl").as_posix(),
            "preview_dir": (tmp_path / "previews").as_posix(),
        },
        "shape_probabilities": {
            "cube": 1.0,
            "rectangular_prism": 0.0,
            "cylinder": 0.0,
            "cone": 0.0,
            "sphere": 0.0,
            "torus": 0.0,
            "pyramid": 0.0,
            "wedge": 0.0,
        },
        "parameter_ranges": {
            "width": [5.0, 10.0],
            "height": [5.0, 10.0],
            "depth": [5.0, 10.0],
            "radius": [3.0, 5.0],
            "inner_radius": [2.0, 3.0],
            "outer_radius": [4.0, 5.0],
            "thickness": [1.0, 2.0],
            "top_radius": [1.0, 2.0],
        },
    }

    records = generate_dataset(count=3, config=config)
    assert len(records) == 3
    assert (tmp_path / "metadata" / "primitive_metadata.csv").exists()
    assert len(list((tmp_path / "stl").glob("*.stl"))) == 3
    assert len(list((tmp_path / "metadata").glob("primitive_*.json"))) == 3


def test_generate_dataset_append_continues_numbering(tmp_path):
    config = {
        "seed": 123,
        "render_previews": False,
        "prompt_selection": {"descriptive_bias": 1.0},
        "directories": {
            "metadata_dir": (tmp_path / "metadata").as_posix(),
            "stl_dir": (tmp_path / "stl").as_posix(),
            "preview_dir": (tmp_path / "previews").as_posix(),
        },
        "shape_probabilities": {
            "cube": 0.0,
            "rectangular_prism": 0.0,
            "cylinder": 1.0,
            "cone": 0.0,
            "sphere": 0.0,
            "torus": 0.0,
            "pyramid": 0.0,
            "wedge": 0.0,
        },
        "parameter_ranges": {
            "width": [5.0, 10.0],
            "height": [10.0, 20.0],
            "depth": [5.0, 10.0],
            "radius": [3.0, 4.0],
            "inner_radius": [2.0, 3.0],
            "outer_radius": [4.0, 5.0],
            "thickness": [1.0, 2.0],
            "top_radius": [1.0, 2.0],
        },
    }

    first_records = generate_dataset(count=2, config=config)
    second_records = generate_dataset(count=2, config=config, append=True)

    assert first_records[0].id == "primitive_000001"
    assert second_records[0].id == "primitive_000003"
    assert len(list((tmp_path / "stl").glob("*.stl"))) == 4


def test_generate_prompt_variants_include_descriptors_for_extreme_cylinder():
    variants = generate_prompt_variants(
        "cylinder",
        {"radius": 28.0, "height": 10.0},
        {
            "width": (5.0, 60.0),
            "height": (5.0, 80.0),
            "depth": (5.0, 60.0),
            "radius": (3.0, 30.0),
            "inner_radius": (2.0, 20.0),
            "outer_radius": (5.0, 30.0),
            "thickness": (1.0, 10.0),
            "top_radius": (1.0, 20.0),
        },
    )
    assert any("wide cylinder" in variant for variant in variants)


def test_adjective_focus_sample_stays_in_extreme_bands():
    values = [adjective_focus_sample(0.0, 100.0) for _ in range(100)]
    assert all(value <= 30.0 or value >= 70.0 for value in values)
