"""Streamlit UI for interactive prompt-to-STL generation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import numpy as np
import streamlit as st
import torch

from src.data_generation.preview_renderer import render_mesh_preview
from src.geometry.mesh_validator import validate_mesh
from src.geometry.primitive_builder import rebuild_primitive_from_vector
from src.geometry.stl_exporter import export_mesh_to_stl
from src.inference.composite_pipeline import (
    load_composite_inference_bundle,
    predict_composite_prompt_result,
)
from src.inference.pipeline import load_inference_bundle
from src.schemas.prediction_schema import CompositePrediction, PrimitivePrediction
from src.ui.dashboard import (
    COMPOSITE_EXAMPLE_PROMPTS,
    PRIMITIVE_EXAMPLE_PROMPTS,
    PROJECT_ROOT,
    format_decimal,
    format_percent,
    load_project_snapshot,
)
from src.utils.config_loader import load_yaml_config
from src.utils.file_utils import ensure_directory, write_json
from src.utils.constants import INDEX_TO_SHAPE_TYPE, SHAPE_TYPES


PRIMITIVE_CONFIG_PATH = PROJECT_ROOT / "configs" / "inference_config.yaml"
COMPOSITE_CONFIG_PATH = PROJECT_ROOT / "configs" / "composite_config.yaml"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "prediction"


@st.cache_resource(show_spinner=False)
def _load_primitive_bundle():
    config = load_yaml_config(PRIMITIVE_CONFIG_PATH)
    return (
        config,
        load_inference_bundle(
            checkpoint_path=config.get("checkpoint_path", "outputs/models/primitive_model.pt"),
            dataset_artifact_path=config.get("dataset_artifact_path", "data/processed/primitive_dataset.pt"),
        ),
    )


@st.cache_resource(show_spinner=False)
def _load_composite_bundle():
    config = load_yaml_config(COMPOSITE_CONFIG_PATH)
    return (
        config,
        load_composite_inference_bundle(
            checkpoint_path=config.get("checkpoint_path", "outputs/models/composite_model.pt"),
            dataset_artifact_path=config.get("processed_dataset_path", "data/composite/processed/composite_dataset.pt"),
        ),
    )


def _save_primitive_prediction(prompt: str) -> dict:
    config, bundle = _load_primitive_bundle()
    prediction = _predict_primitive_for_ui(bundle, prompt)
    rebuilt = rebuild_primitive_from_vector(prediction.shape_type, prediction.param_vector, prompt=prompt)

    output_root = ensure_directory(PROJECT_ROOT / config.get("output_dir", "outputs/generated_stl"))
    prediction_root = ensure_directory(PROJECT_ROOT / "outputs" / "predictions")
    stem = f"{_slugify(prompt)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    stl_path = Path(export_mesh_to_stl(rebuilt.mesh, output_root / f"{stem}.stl"))
    preview_path = Path(render_mesh_preview(rebuilt.mesh, output_root / f"{stem}.png", title=prompt))
    final_prediction = PrimitivePrediction(
        shape_type=prediction.shape_type,
        shape_index=prediction.shape_index,
        param_vector=prediction.param_vector,
        decoded_params=rebuilt.params,
        valid_mesh=prediction.valid_mesh,
        stl_path=stl_path.as_posix(),
        preview_path=preview_path.as_posix(),
    )
    write_json(prediction_root / f"{stem}.json", final_prediction.model_dump())
    return {
        "kind": "primitive",
        "prompt": prompt,
        "prediction": final_prediction,
        "detail_rows": [(name, f"{value:.2f}") for name, value in final_prediction.decoded_params.items()],
        "score_summary": _compute_primitive_scores(bundle, prompt),
    }


def _save_composite_prediction(prompt: str) -> dict:
    _, bundle = _load_composite_bundle()
    result = predict_composite_prompt_result(bundle, prompt)

    output_root = ensure_directory(PROJECT_ROOT / "outputs" / "generated_composite_stl")
    prediction_root = ensure_directory(PROJECT_ROOT / "outputs" / "predictions")
    stem = f"{_slugify(prompt)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    stl_path = Path(export_mesh_to_stl(result.mesh, output_root / f"{stem}.stl"))
    preview_path = Path(render_mesh_preview(result.mesh, output_root / f"{stem}.png", title=prompt))
    final_prediction = CompositePrediction(
        prompt=result.prediction.prompt,
        predicted_ops=result.prediction.predicted_ops,
        template_sample_id=result.prediction.template_sample_id,
        template_recipe_name=result.prediction.template_recipe_name,
        template_prompt=result.prediction.template_prompt,
        operation_count=result.prediction.operation_count,
        valid_mesh=result.prediction.valid_mesh,
        reconstruction_mode=result.prediction.reconstruction_mode,
        used_template_fallback=result.prediction.used_template_fallback,
        stl_path=stl_path.as_posix(),
        preview_path=preview_path.as_posix(),
    )
    write_json(prediction_root / f"{stem}.json", final_prediction.model_dump())
    return {
        "kind": "composite",
        "prompt": prompt,
        "prediction": final_prediction,
        "detail_rows": [(f"{index + 1}.", operation["op"]) for index, operation in enumerate(result.operations)],
        "score_summary": _compute_composite_scores(bundle, prompt),
    }


def _compute_primitive_scores(bundle, prompt: str) -> dict:
    token_tensor, lexical_tensor = _prepare_primitive_inputs(bundle, prompt)
    with torch.no_grad():
        outputs = bundle.model(token_tensor, lexical_features=lexical_tensor)
        shape_probs = torch.softmax(outputs["shape_logits"], dim=1).squeeze(0)

    top_count = min(3, shape_probs.shape[0])
    top_probs, top_indices = torch.topk(shape_probs, k=top_count)
    top_candidates = [
        {"candidate": SHAPE_TYPES[index], "probability": float(probability)}
        for probability, index in zip(top_probs.tolist(), top_indices.tolist(), strict=True)
    ]
    top_confidence = top_candidates[0]["probability"] if top_candidates else None
    runner_up = top_candidates[1]["probability"] if len(top_candidates) > 1 else None
    confidence_gap = (top_confidence - runner_up) if top_confidence is not None and runner_up is not None else None
    return {
        "headline": {
            "Primary shape confidence": top_confidence,
            "Confidence gap": confidence_gap,
        },
        "rows": top_candidates,
    }


def _prepare_primitive_inputs(bundle, prompt: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    token_ids = bundle.encoder.encode(prompt, max_length=bundle.max_length)
    token_tensor = torch.tensor([token_ids], dtype=torch.long)

    expected_lexical_dim = int(getattr(bundle.model.prompt_encoder, "lexical_feature_dim", 0))
    if expected_lexical_dim <= 0:
        return token_tensor, None

    lexical_features = list(bundle.encoder.encode_lexical_features(prompt))
    if len(lexical_features) < expected_lexical_dim:
        lexical_features.extend([0.0] * (expected_lexical_dim - len(lexical_features)))
    elif len(lexical_features) > expected_lexical_dim:
        lexical_features = lexical_features[:expected_lexical_dim]

    lexical_tensor = torch.tensor([lexical_features], dtype=torch.float32)
    return token_tensor, lexical_tensor


def _predict_primitive_for_ui(bundle, prompt: str) -> PrimitivePrediction:
    token_tensor, lexical_tensor = _prepare_primitive_inputs(bundle, prompt)

    with torch.no_grad():
        outputs = bundle.model(token_tensor, lexical_features=lexical_tensor)
        shape_index = int(outputs["shape_logits"].argmax(dim=1).item())
        normalized_params = outputs["param_vector_pred"].squeeze(0).numpy()

    decoded_vector = bundle.normalizer.inverse_transform(np.asarray([normalized_params], dtype=np.float32))[0]
    shape_type = INDEX_TO_SHAPE_TYPE[shape_index]
    rebuilt = rebuild_primitive_from_vector(shape_type, decoded_vector.tolist(), prompt=prompt)
    validation = validate_mesh(rebuilt.mesh)
    return PrimitivePrediction(
        shape_type=shape_type,
        shape_index=shape_index,
        param_vector=decoded_vector.tolist(),
        decoded_params=rebuilt.params,
        valid_mesh=validation.valid,
        stl_path=None,
        preview_path=None,
    )


def _compute_composite_scores(bundle, prompt: str) -> dict:
    token_ids = bundle.encoder.encode(prompt, max_length=bundle.max_prompt_length)
    lexical_features = bundle.encoder.encode_lexical_features(prompt)
    token_tensor = torch.tensor([token_ids], dtype=torch.long)
    lexical_tensor = torch.tensor([lexical_features], dtype=torch.float32)

    with torch.no_grad():
        sequence_logits, _, recipe_logits, _ = bundle.model(token_tensor, lexical_features=lexical_tensor)

    sequence_probs = torch.softmax(sequence_logits, dim=-1).squeeze(0)
    predicted_ids = sequence_probs.argmax(dim=-1).tolist()

    op_rows: list[dict[str, float | str]] = []
    for step_index, op_index in enumerate(predicted_ids, start=1):
        op_name = bundle.op_id_to_name.get(op_index, "<unknown>")
        if op_name == "<pad>":
            continue
        op_rows.append(
            {
                "step": step_index,
                "operation": op_name,
                "confidence": float(sequence_probs[step_index - 1, op_index].item()),
            }
        )

    recipe_name = None
    recipe_confidence = None
    if recipe_logits is not None:
        recipe_probs = torch.softmax(recipe_logits, dim=1).squeeze(0)
        recipe_index = int(recipe_probs.argmax().item())
        recipe_name = bundle.recipe_id_to_name.get(recipe_index)
        recipe_confidence = float(recipe_probs[recipe_index].item())

    op_confidences = [float(row["confidence"]) for row in op_rows]
    mean_op_confidence = sum(op_confidences) / len(op_confidences) if op_confidences else None
    min_op_confidence = min(op_confidences) if op_confidences else None
    return {
        "headline": {
            "Recipe confidence": recipe_confidence,
            "Mean op confidence": mean_op_confidence,
            "Lowest op confidence": min_op_confidence,
        },
        "recipe_name": recipe_name,
        "rows": op_rows,
    }


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --panel: rgba(8, 18, 33, 0.72);
          --line: rgba(169, 196, 255, 0.16);
          --text: #edf4ff;
          --muted: #93a9c9;
          --accent: #7ae7c7;
          --accent-2: #ffc96b;
        }
        .stApp {
          background:
            radial-gradient(circle at top left, rgba(31, 84, 158, 0.35), transparent 28%),
            radial-gradient(circle at top right, rgba(14, 163, 123, 0.16), transparent 24%),
            linear-gradient(180deg, #07101c 0%, #0b1422 52%, #08111d 100%);
          color: var(--text);
        }
        .block-container {
          max-width: 1280px;
          padding-top: 2.5rem;
          padding-bottom: 3rem;
        }
        .hero-shell {
          padding: 1.5rem 0 2rem 0;
          border-bottom: 1px solid var(--line);
          margin-bottom: 1.6rem;
        }
        .eyebrow {
          letter-spacing: 0.24em;
          text-transform: uppercase;
          font-size: 0.78rem;
          color: var(--accent);
          margin-bottom: 0.8rem;
        }
        .hero-title {
          font-size: clamp(2.6rem, 5vw, 4.8rem);
          line-height: 0.95;
          margin: 0;
          max-width: 9ch;
        }
        .hero-copy {
          margin-top: 1rem;
          max-width: 48rem;
          color: var(--muted);
          font-size: 1rem;
        }
        .metric-strip {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 0.85rem;
          margin-top: 1.6rem;
        }
        .metric-chip,
        .panel-shell {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 22px;
          backdrop-filter: blur(18px);
        }
        .metric-chip {
          padding: 0.95rem 1rem;
        }
        .metric-label {
          color: var(--muted);
          font-size: 0.82rem;
          margin-bottom: 0.3rem;
        }
        .metric-value {
          font-size: 1.35rem;
          font-weight: 600;
        }
        .panel-shell {
          padding: 1rem;
        }
        .panel-title {
          font-size: 0.82rem;
          text-transform: uppercase;
          letter-spacing: 0.2em;
          color: var(--accent-2);
          margin-bottom: 0.7rem;
        }
        .prompt-label {
          font-size: 1.05rem;
          font-weight: 600;
          margin-bottom: 0.3rem;
        }
        .prompt-help {
          color: var(--muted);
          font-size: 0.92rem;
          margin-bottom: 0.9rem;
        }
        .preview-frame img {
          border-radius: 18px;
          border: 1px solid var(--line);
        }
        .small-note {
          color: var(--muted);
          font-size: 0.88rem;
        }
        @media (max-width: 900px) {
          .metric-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _set_example_prompt(mode: str, prompt: str) -> None:
    st.session_state["prompt_input"] = prompt
    st.session_state["selected_mode"] = mode


def _panel_open() -> None:
    st.markdown('<div class="panel-shell">', unsafe_allow_html=True)


def _panel_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def _render_metric_strip(snapshot) -> None:
    st.markdown(
        f"""
        <div class="metric-strip">
          <div class="metric-chip">
            <div class="metric-label">Primitive Samples</div>
            <div class="metric-value">{snapshot.primitive_samples:,}</div>
          </div>
          <div class="metric-chip">
            <div class="metric-label">Composite Samples</div>
            <div class="metric-value">{snapshot.composite_samples:,}</div>
          </div>
          <div class="metric-chip">
            <div class="metric-label">Primitive Val Accuracy</div>
            <div class="metric-value">{format_percent(snapshot.primitive_val_accuracy)}</div>
          </div>
          <div class="metric-chip">
            <div class="metric-label">Held-Out Pass Rate</div>
            <div class="metric-value">{format_percent(snapshot.heldout_pass_rate)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_preview_panel(result: dict | None, snapshot) -> None:
    st.markdown('<div class="panel-title">Preview Stage</div>', unsafe_allow_html=True)
    if result is None:
        fallback_image = snapshot.latest_composite_preview_path or snapshot.inspection_grid_path
        if fallback_image and fallback_image.exists():
            st.markdown('<div class="preview-frame">', unsafe_allow_html=True)
            st.image(str(fallback_image), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.caption("Latest inspection artifact available in the repo.")
        else:
            st.info("Run a prompt to generate a fresh STL preview.")
        return

    prediction = result["prediction"]
    preview_path = Path(prediction.preview_path) if prediction.preview_path else None
    if preview_path and preview_path.exists():
        st.markdown('<div class="preview-frame">', unsafe_allow_html=True)
        st.image(str(preview_path), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"**Prompt**  \n`{result['prompt']}`")
    if result["kind"] == "primitive":
        st.markdown(
            f"**Primitive**: `{prediction.shape_type}`  \n"
            f"**Mesh valid**: `{prediction.valid_mesh}`"
        )
    else:
        st.markdown(
            f"**Recipe**: `{prediction.template_recipe_name}`  \n"
            f"**Reconstruction**: `{prediction.reconstruction_mode}`  \n"
            f"**Mesh valid**: `{prediction.valid_mesh}`"
        )

    stl_path = Path(prediction.stl_path) if prediction.stl_path else None
    if stl_path and stl_path.exists():
        with stl_path.open("rb") as handle:
            st.download_button(
                "Download STL",
                data=handle.read(),
                file_name=stl_path.name,
                mime="model/stl",
                use_container_width=True,
            )
        st.caption(f"Saved to `{stl_path.relative_to(PROJECT_ROOT).as_posix()}`")


def _render_result_details(result: dict | None) -> None:
    st.markdown('<div class="panel-title">Decoded Details</div>', unsafe_allow_html=True)
    if result is None:
        st.write("Choose a mode, enter a prompt, and generate an artifact.")
        return

    prediction = result["prediction"]
    if result["kind"] == "primitive":
        rows = [{"Parameter": key, "Value": value} for key, value in result["detail_rows"]]
        st.table(rows)
    else:
        rows = [{"Step": key, "Operation": value} for key, value in result["detail_rows"]]
        st.table(rows)
        st.caption(
            f"Template sample `{prediction.template_sample_id}` selected from prompt `{prediction.template_prompt}`."
        )

    with st.expander("Prediction Payload", expanded=False):
        st.json(prediction.model_dump())

    score_summary = result.get("score_summary")
    if score_summary:
        st.markdown('<div class="panel-title" style="margin-top: 1rem;">Model Scores</div>', unsafe_allow_html=True)
        headline = score_summary.get("headline", {})
        metric_columns = st.columns(len(headline)) if headline else []
        for column, (label, value) in zip(metric_columns, headline.items(), strict=True):
            with column:
                if value is None:
                    st.metric(label, "--")
                else:
                    st.metric(label, f"{value * 100:.1f}%")

        if result["kind"] == "primitive":
            rows = score_summary.get("rows", [])
            st.table(
                [
                    {"Candidate": row["candidate"], "Probability": f"{float(row['probability']) * 100:.1f}%"}
                    for row in rows
                ]
            )
        else:
            recipe_name = score_summary.get("recipe_name")
            if recipe_name:
                st.caption(f"Predicted recipe head: `{recipe_name}`")
            rows = score_summary.get("rows", [])
            st.table(
                [
                    {
                        "Step": int(row["step"]),
                        "Operation": row["operation"],
                        "Confidence": f"{float(row['confidence']) * 100:.1f}%",
                    }
                    for row in rows
                ]
            )


def _render_project_panel(snapshot) -> None:
    st.markdown('<div class="panel-title">Saved Model Scorecard</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.metric("Primitive Val MAE", format_decimal(snapshot.primitive_val_mae))
        st.metric("Composite Exact Seq", format_percent(snapshot.composite_val_exact_accuracy))
        st.metric("Composite Val MAE", format_decimal(snapshot.composite_val_param_mae))
    with right:
        st.metric("Held-Out Structure", format_percent(snapshot.heldout_structure_rate))
        st.metric("Held-Out Transform MAE", format_decimal(snapshot.heldout_transform_mae))
        st.markdown(
            '<div class="small-note">The UI reads current repo artifacts directly, so these values track the saved baseline rather than hardcoded copy.</div>',
            unsafe_allow_html=True,
        )


def _prompt_help_text(mode: str) -> str:
    if mode == "Composite":
        return (
            "Describe a multi-part shape in plain language. Examples: "
            "`two upright posts joined by a top beam`, "
            "`base block with central pillar and round top`."
        )
    return (
        "Describe a single primitive shape with modifiers. Examples: "
        "`tall narrow cylinder`, `wide rectangular prism`, `small sphere`."
    )


def main() -> None:
    st.set_page_config(page_title="MachineLearningDesign", layout="wide")
    _inject_css()
    snapshot = load_project_snapshot(PROJECT_ROOT)

    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = COMPOSITE_EXAMPLE_PROMPTS[0]
    if "selected_mode" not in st.session_state:
        st.session_state["selected_mode"] = "Composite"

    st.markdown(
        """
        <div class="hero-shell">
          <div class="eyebrow">MachineLearningDesign</div>
          <h1 class="hero-title">Prompt, inspect, export.</h1>
          <div class="hero-copy">
            A focused workspace for turning language prompts into primitive or additive composite STL artifacts,
            with the saved model baselines and generated previews kept in view.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_metric_strip(snapshot)

    controls_col, preview_col = st.columns([0.95, 1.05], gap="large")
    with controls_col:
        _panel_open()
        st.markdown('<div class="panel-title">Generation Workspace</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Mode",
            ["Composite", "Primitive"],
            horizontal=True,
            label_visibility="collapsed",
            key="selected_mode",
        )
        st.markdown(
            '<div class="prompt-label">Describe the object you want to generate</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="prompt-help">{_prompt_help_text(mode)}</div>',
            unsafe_allow_html=True,
        )
        prompt = st.text_area(
            "Prompt",
            key="prompt_input",
            height=190,
            placeholder="Type the object you want here...",
            label_visibility="collapsed",
        )
        st.markdown("**Quick examples**")
        example_prompts = COMPOSITE_EXAMPLE_PROMPTS if mode == "Composite" else PRIMITIVE_EXAMPLE_PROMPTS
        example_columns = st.columns(len(example_prompts))
        for index, (column, example_prompt) in enumerate(zip(example_columns, example_prompts, strict=True), start=1):
            with column:
                st.button(
                    example_prompt,
                    key=f"{mode.lower()}-example-{index}",
                    use_container_width=True,
                    on_click=_set_example_prompt,
                    args=(mode, example_prompt),
                )

        generate = st.button("Generate STL", use_container_width=True, type="primary")
        st.markdown(
            '<div class="small-note">Primitive mode uses the prompt-conditioned primitive checkpoint. Composite mode routes through the additive recipe model and structural decoder.</div>',
            unsafe_allow_html=True,
        )
        _panel_close()

        if generate:
            cleaned_prompt = prompt.strip()
            if not cleaned_prompt:
                st.warning("Enter a prompt before generating.")
            else:
                with st.spinner("Running inference and rendering preview..."):
                    st.session_state["latest_result"] = (
                        _save_composite_prediction(cleaned_prompt)
                        if mode == "Composite"
                        else _save_primitive_prediction(cleaned_prompt)
                    )

    with preview_col:
        _panel_open()
        _render_preview_panel(st.session_state.get("latest_result"), snapshot)
        _panel_close()

    lower_left, lower_right = st.columns([1.05, 0.95], gap="large")
    with lower_left:
        _panel_open()
        _render_result_details(st.session_state.get("latest_result"))
        _panel_close()
    with lower_right:
        _panel_open()
        _render_project_panel(snapshot)
        _panel_close()


if __name__ == "__main__":
    main()
