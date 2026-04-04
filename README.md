# ml-shape-generator

Baseline v1 for a prompt-to-STL machine learning pipeline that generates primitive 3D shapes, preprocesses training data, trains a simple prompt-conditioned model, and reconstructs valid STL outputs from predictions.

## Scope

This repository currently focuses on:

- primitive dataset generation
- prompt encoding and preprocessing
- primitive shape classification and parameter regression
- deterministic geometry reconstruction
- STL export and optional previews
- composite additive-shape generation, training, and prompt-to-STL inference

Boolean subtraction and more expressive composite decoding are still deferred to the next phase.

## Status

The current repo state is documented in [CURRENT_STATUS.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\CURRENT_STATUS.md).

Working baseline status:

- primitive dataset built to 1,000 samples
- chunked append-safe generation is in place
- adjective-focused data generation is available
- primitive model training and prompt-to-STL inference are working
- prompt-aware deterministic decoding is now applied during inference to improve modifier fidelity
- composite additive dataset generation, sequence training, and prompt-to-STL inference are working
- composite append-safe generation and held-out prompt evaluation are now in place
- composite artifacts now support a true held-out prompt split excluded from training
- composite inference now includes recipe-aware routing and structural stabilization for the current additive recipe family
- the composite prompt library now spans 21 additive recipe families with broader paraphrase coverage

Latest visual inspection asset:

- [inspection_grid.png](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\generated_stl\inspection_grid.png)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Launch the interactive UI:

```bash
streamlit run streamlit_app.py
```

The UI wraps the existing primitive and composite inference pipelines, writes generated artifacts into `outputs/`, and exposes previews plus STL downloads in a single workspace.

## Commands

Generate primitive data:

```bash
python -m src.data_generation.generate_primitives --count 500 --render-previews
```

Generate data in smaller append-safe chunks:

```bash
python -m src.data_generation.generate_primitives --count 125 --append --no-render-previews
python -m src.data_generation.generate_primitives --count 125 --append --no-render-previews
```

The generator will continue sample numbering automatically when `--append` is used, so chunked runs can grow the dataset without overwriting earlier samples.

Generate an adjective-focused chunk:

```bash
python -m src.data_generation.generate_primitives --config configs/dataset_config_adjective_focus.yaml --count 125 --append --no-render-previews
```

Build processed datasets:

```bash
python -m src.preprocessing.build_dataset
```

Train the primitive model:

```bash
python -m src.training.train_primitives
```

Evaluate the saved checkpoint:

```bash
python -m src.training.evaluate
```

Evaluate contrastive prompt behavior:

```bash
python -m src.training.evaluate_prompt_contrasts
```

Generate the additive composite baseline dataset:

```bash
python -m src.data_generation.generate_composite_shapes
```

Grow the composite dataset in append-safe chunks:

```bash
python -m src.data_generation.generate_composite_shapes --count 240 --append
```

Grow the composite dataset with a variation-focused config:

```bash
python -m src.data_generation.generate_composite_shapes --config configs/composite_config_variation_focus.yaml --count 720 --append
```

Grow the composite dataset with a family-focused config:

```bash
python -m src.data_generation.generate_composite_shapes --config configs/composite_config_family_focus.yaml --count 480 --append
```

Grow the composite dataset with a narrow geometry-contrast config:

```bash
python -m src.data_generation.generate_composite_shapes --config configs/composite_config_geometry_contrast.yaml --count 480 --append
```

Build the composite training artifact:

```bash
python -m src.preprocessing.build_composite_dataset
```

Evaluate the composite dataset:

```bash
python -m src.training.evaluate_composite_dataset
```

Evaluate composite prompt behavior:

```bash
python -m src.training.evaluate_composite_prompts
```

Evaluate held-out composite prompt behavior:

```bash
python -m src.training.evaluate_composite_heldout_prompts
```

Evaluate composite layout fidelity:

```bash
python -m src.training.evaluate_composite_layouts
```

Analyze held-out composite failure clusters:

```bash
python -m src.training.analyze_composite_failures
```

Train the composite sequence baseline:

```bash
python -m src.training.train_composite
```

Generate a composite STL from a prompt:

```bash
python -m src.inference.generate_composite_from_prompt --prompt "tower with sphere top"
```

Generate an STL from a prompt:

```bash
python -m src.inference.generate_from_prompt --prompt "short wide cylinder"
```

Run tests:

```bash
pytest
```

## Project Notes

- Mesh generation uses deterministic geometry builders rather than raw mesh prediction.
- Parameter outputs are clamped and validated before STL export.
- The first model intentionally stays simple to make failures inspectable.
- Generated artifacts are written into `data/` and `outputs/`.
- Composite generation currently supports additive primitives plus `scale` and `translate`.
- Boolean subtraction is explicitly deferred to a later composite phase.
- Composite sequence training now includes a second head for normalized composite parameter regression.
- Composite sequence training now also uses lexical prompt features, train-split prompt augmentation, and heavier weighting on layout fields in the composite parameter loss.
- Composite sequence training now also learns a small family-specific structure target vector so bridge clearance and single-vs-paired top placement become explicit supervision targets.
- Composite prompt inference reconstructs meshes by selecting a recipe-family template, then decoding learned dimensions against that structure while preserving learned layout anchors where the family is stable enough to relax template placement.
- Composite template selection now also compares predicted structure targets against stored artifact examples.
- Composite prompt evaluation reports recipe match, operation-sequence match, and structural checks for canonical prompts across the current recipe family.
- Held-out composite prompt evaluation now reads the actual held-out artifact split instead of only a hardcoded prompt list.
- Composite layout evaluation now reports shape, scale, and transform MAE against stored canonical and held-out examples.
- Composite failure analysis now summarizes held-out misses by family, confusion pair, layout variant, and prompt.
- The current composite dataset has been expanded to a 21-recipe additive baseline with prompt-aligned spatial variants such as left/right/front/back shifts and wide/narrow spans.
- The repo now includes [composite_config_variation_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_variation_focus.yaml) to bias future growth toward non-canonical spatial variants.
- The repo now includes [composite_config_family_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_family_focus.yaml) to overweight the recipe families that dominate the held-out failure report.
- The repo now includes [composite_config_contrastive_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_contrastive_focus.yaml) to generate near-lookalike bridge and pyramid prompts for the remaining hard confusion pairs.
- The current focused-family, structural-separation, contrastive-focus, and narrow geometry-contrast runs expanded the composite dataset to `9,008` samples and the harder held-out split to `2,196` prompt cases.
- Latest composite evals are `1311/1417` on canonical prompts and `2030/2196` on held-out prompts.
- Recipe-conditioned composite training was tested but remains disabled by default in [composite_config.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config.yaml), because it regressed held-out generalization on the current dataset.
- The latest narrow geometry-contrast pass kept the reports a little above `0.92`, but it did not materially clear the hardest bridge/platform confusions; the remaining misses are still concentrated rather than random, mainly around `sphere_bridge`, `pyramid_platform`, `tower_bridge`, and `capped_arch_posts`.
