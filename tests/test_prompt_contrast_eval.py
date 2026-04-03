from __future__ import annotations

from src.training.evaluate_prompt_contrasts import _evaluate_case, _footprint


def test_evaluate_case_passes_for_expected_contrast():
    case = {
        "name": "Synthetic Contrast",
        "expected_shape": "cylinder",
        "first_prompt": "short wide cylinder",
        "second_prompt": "tall narrow cylinder",
        "checks": [
            {
                "label": "radius contrast",
                "extractor": lambda p: p["decoded_params"]["radius"],
                "comparator": lambda left, right, margin: left > right + margin,
                "margin": 1.0,
            },
            {
                "label": "height contrast",
                "extractor": lambda p: p["decoded_params"]["height"],
                "comparator": lambda left, right, margin: left + margin < right,
                "margin": 1.0,
            },
        ],
    }
    predictions = {
        "short wide cylinder": {
            "shape_type": "cylinder",
            "decoded_params": {"radius": 20.0, "height": 18.0},
        },
        "tall narrow cylinder": {
            "shape_type": "cylinder",
            "decoded_params": {"radius": 8.0, "height": 50.0},
        },
    }
    result = _evaluate_case(case, predictions)
    assert result["passed"]


def test_footprint_uses_width_and_depth_average():
    prediction = {"decoded_params": {"width": 20.0, "depth": 30.0}}
    assert _footprint(prediction) == 25.0
