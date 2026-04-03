# Current Status

## v1 Baseline

The repository now has a working v1 prompt-to-STL baseline for primitive 3D shapes.

Implemented and verified:

- primitive dataset generation with STL export
- append-safe chunked dataset growth
- prompt-aware prompt generation with adjective-focused sampling support
- preprocessing into a training artifact for PyTorch
- primitive classifier plus parameter regressor
- deterministic geometry reconstruction with mesh validation
- prompt-aware parameter adjustment during inference
- STL and preview export from prompt input
- automated tests covering data generation, preprocessing, modeling, inference, and validation

## Current Dataset

Current primitive dataset size: `1,000` samples

Current shape counts:

- `cube`: 117
- `rectangular_prism`: 168
- `cylinder`: 204
- `cone`: 121
- `sphere`: 88
- `torus`: 87
- `pyramid`: 102
- `wedge`: 113

Data sources used to reach this state:

- several balanced 125-sample append chunks
- one adjective-focused 125-sample append chunk using [dataset_config_adjective_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\dataset_config_adjective_focus.yaml)

## Current Model

The current model stack combines:

- tokenized prompt inputs
- a bidirectional GRU prompt encoder
- explicit lexical modifier features
- a shared backbone with classification and regression heads

The geometry stage now also applies prompt-aware decoding rules for modifiers like:

- `short`
- `tall`
- `wide`
- `narrow`
- `small`
- `large`
- `thin`
- `thick`

This keeps the architecture aligned with the original plan:

- ML predicts the object class and rough parameter region
- deterministic geometry logic enforces printable and semantically reasonable outputs

## Latest Training Result

Latest training artifact:

- checkpoint: [primitive_model.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models\primitive_model.pt)
- metrics: [train_metrics.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\train_metrics.json)
- processed dataset: [primitive_dataset.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\processed\primitive_dataset.pt)

Final epoch summary:

- validation accuracy: `1.0`
- validation parameter MAE: about `0.1323` to `0.1437` depending on checkpoint slice; latest contrast-stable run remains `1.0` accuracy with `1.0` valid rebuild rate
- valid rebuild rate: `1.0`

These numbers show the baseline is stable on the synthetic dataset. They do not mean the model fully understands prompt language on its own. The prompt-aware decoding layer is still doing important work.

## Prompt Checks

Recent prompt checks now produce directionally sensible outputs:

- `short wide cylinder` -> radius `24.17`, height `24.40`
- `tall narrow cylinder` -> radius `10.57`, height `62.14`
- `short wide pyramid` -> width `45.08`, depth `46.46`, height `23.07`
- `narrow rectangular prism` -> width `18.10`, depth `18.43`, height `48.96`

Generated inspection assets:

- contact sheet: [inspection_grid.png](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\generated_stl\inspection_grid.png)
- contrast report JSON: [prompt_contrasts.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\prompt_contrasts.json)
- contrast report Markdown: [prompt_contrasts.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\prompt_contrasts.md)

## Composite Baseline

The project now also has a real composite dataset baseline:

- generator: [generate_composite_shapes.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\data_generation\generate_composite_shapes.py)
- builder: [composite_builder.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\geometry\composite_builder.py)
- preprocessing: [build_composite_dataset.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\preprocessing\build_composite_dataset.py)
- trainer: [train_composite.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\train_composite.py)
- dataset report: [evaluate_composite_dataset.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\evaluate_composite_dataset.py)
- prompt report: [evaluate_composite_prompts.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\evaluate_composite_prompts.py)
- held-out prompt report: [evaluate_composite_heldout_prompts.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\evaluate_composite_heldout_prompts.py)
- config: [composite_config.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config.yaml)

Current composite dataset:

- `3,960` samples in [data/composite/metadata/composite_metadata.csv](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\metadata\composite_metadata.csv)
- matching STL files in [data/composite/stl](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\stl)
- processed artifact in [composite_dataset.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\processed\composite_dataset.pt)

Current composite artifact split:

- trainable examples: `3,084`
- held-out examples: `876`

Current recipe coverage:

- `pyramid_pair`
- `arch_posts`
- `stepped_platform`
- `ramp_tower`
- `pyramid_platform`
- `offset_blocks`
- `side_spheres_bar`
- `sphere_bridge`
- `sphere_on_base`
- `dual_cylinders`
- `dual_spheres_base`
- `stacked_tower`
- `cylinder_bridge`
- `pyramid_tower`
- `stepped_tower`
- `stepped_pyramid`
- `pyramid_bridge`
- `stepped_pyramid_pair`
- `tower_bridge`
- `capped_arch_posts`
- `stepped_pyramid_bridge`

Supported composite operations in the current baseline:

- `add_cube`
- `add_cylinder`
- `add_sphere`
- `add_pyramid`
- `add_wedge`
- `add_rectangular_prism`
- `scale`
- `translate`

Not yet implemented in the builder:

- boolean subtraction operations such as `subtract_cylinder`

## Composite Model Baseline

The composite phase now has a minimal real model baseline:

- model: [composite_sequence_net.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\models\composite_sequence_net.py)
- checkpoint: [composite_model.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models\composite_model.pt)
- metrics: [composite_train_metrics.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_train_metrics.json)
- inference CLI: [generate_composite_from_prompt.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\inference\generate_composite_from_prompt.py)
- inference pipeline: [composite_pipeline.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\inference\composite_pipeline.py)

Current formulation:

- input: prompt text
- targets:
  - fixed-length operation-token sequence
  - normalized fixed-length composite parameter vector
- training signal:
  - token sequence inputs
  - lexical prompt feature inputs
  - train-split prompt augmentation using alternate in-family prompts
- scope: additive recipes only
- held-out prompt rows are excluded from training and validation

Current composite dataset report:

- JSON: [composite_dataset_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_dataset_report.json)
- Markdown: [composite_dataset_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_dataset_report.md)
- Prompt evaluation JSON: [composite_prompt_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_prompt_report.json)
- Prompt evaluation Markdown: [composite_prompt_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_prompt_report.md)
- Held-out prompt evaluation JSON: [composite_heldout_prompt_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_heldout_prompt_report.json)
- Held-out prompt evaluation Markdown: [composite_heldout_prompt_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_heldout_prompt_report.md)

Current composite report highlights:

- sample count: `3,960`
- valid rebuild rate: `1.0`
- mean extent: about `42.334`

Current composite training result:

- validation token accuracy reached `1.0`
- validation exact sequence accuracy reached `1.0`
- validation parameter MAE reached about `0.0427` at the best checkpoint on the normalized composite parameter target

This is useful as a proof of pipeline correctness, but it is still likely overfit because the recipe family is synthetic and the prompt space is still fairly constrained.

Current composite prompt evaluation result:

- recipe match rate: `1.0`
- exact sequence match rate: `1.0`
- structure pass rate: `1.0`
- evaluated canonical prompt cases: `126`

Current composite held-out prompt evaluation result:

- recipe match rate: about `0.9463`
- sequence signature match rate: about `0.9463`
- structure pass rate: about `0.9783`
- overall pass rate: about `0.9463`
- evaluated held-out prompt rows: `876`

## Composite Inference Check

Composite prompt-to-STL inference is now working for the current additive baseline.

Latest real prompt check:

- prompt: `base block with central pillar and round top`
- predicted op tokens: `add_rectangular_prism`, `scale`, `add_sphere`
- selected template recipe: `stacked_tower`
- reconstructed operation count: `4`
- valid mesh: `true`
- reconstruction mode: `predicted_params`
- template fallback used: `false`
- STL output: [base_block_with_central_pillar_and_round_top_20260403_120616.stl](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\generated_composite_stl\base_block_with_central_pillar_and_round_top_20260403_120616.stl)
- preview output: [base_block_with_central_pillar_and_round_top_20260403_120616.png](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\generated_composite_stl\base_block_with_central_pillar_and_round_top_20260403_120616.png)

Current composite inference strategy:

- predict a fixed-length operation-token sequence from prompt text
- find the best matching recipe example from the processed composite artifact
- decode learned normalized dimensions against that recipe-family structure
- keep explicit layout transforms anchored to the selected recipe template to preserve structure
- validate and export the final STL

This is intentionally conservative. It moves the system beyond pure template reuse without allowing free-form layout drift to break the structure.

Recent fixes that materially improved composite output quality:

- cylinders and cones now follow the repo-wide `y`-up height convention
- composite scale operations now preserve centroid correctly instead of dragging parts across the scene
- composite inference now records the exact selected template sample ID for reproducibility and debugging
- composite inference now combines model sequence similarity with normalized prompt semantics and recipe-level cue routing
- composite training now predicts normalized composite parameter vectors and composite inference uses those learned dimensions inside the selected recipe family
- composite preprocessing now builds a true held-out prompt split so some generated prompt variants are excluded from training
- composite inference now applies recipe-specific structural stabilization after parameter decoding for families like `sphere_on_base`, `sphere_bridge`, `side_spheres_bar`, `dual_cylinders`, `offset_blocks`, `stacked_tower`, and `ramp_tower`
- the composite prompt library now covers 21 recipe families with broader train and held-out paraphrase variation
- composite routing now handles the widened family overlap across `cylinder_bridge`, `pyramid_tower`, `pyramid_pair`, `stepped_platform`, `stacked_tower`, `ramp_tower`, `stepped_tower`, `pyramid_bridge`, `dual_spheres_base`, `stepped_pyramid`, `tower_bridge`, `stepped_pyramid_pair`, `capped_arch_posts`, and `stepped_pyramid_bridge`
- composite training now refreshes checkpoints correctly even when the best exact-sequence score ties, so newer artifacts replace stale checkpoints
- composite preprocessing now expands the train split with alternate in-family prompts, growing the current train prompt count from `2,467` base examples to `7,401` prompt records
- composite sequence training and inference now consume explicit lexical prompt features in addition to token embeddings

## What Is Solid

- the dataset and training pipeline are functional
- the generator can grow in manageable chunks
- STL outputs are valid and inspectable
- modifier-heavy prompt cases now decode much more sensibly than the original baseline
- composite prompts can now be decoded into valid additive meshes through the template-backed inference path
- held-out composite paraphrases are now tracked explicitly instead of inferred from spot checks

## Remaining Limits

- the dataset is still synthetic and relatively small
- model metrics are likely optimistic because the task is narrow and the prompt space is controlled
- prompt semantics currently depend on both learned behavior and deterministic decoding rules
- composite generation is additive-only and does not yet cover booleans
- composite inference still anchors explicit layout transforms to the selected recipe template rather than freely predicting full spatial arrangement
- the current composite model has learned the current recipe family, but that family is still not diverse enough to claim robust generalization
- the held-out split is still recipe-family constrained rather than a broader external prompt distribution
- the current 21-family split remains usefully hard, but further routing changes are now showing diminishing returns
- the latest focused router pass cleaned up canonical prompt routing for the new families, but held-out failures remain concentrated around `sphere_bridge -> capped_arch_posts`, `cylinder_bridge -> capped_arch_posts`, and `arch_posts -> capped_arch_posts`
- the first model-facing generalization pass is now in place, but it did not materially improve the current held-out bottlenecks, which means the next gains will need better dataset realism or a less template-anchored composite decoder rather than more prompt rephrasing alone

## Recommended Next Steps

Priority order:

1. Lock in this v1 baseline and keep the current checkpoint as a known-good milestone.
2. Grow the primitive dataset further in adjective-focused and balanced chunks.
3. Keep using the contrast evaluator after retraining to catch prompt regressions early.
4. Add more prompt templates and synonym coverage without exploding ambiguity.
5. Stop the routing cycle here and shift effort into dataset realism and learned layout/parameter responsibility.
6. Add a stricter composite evaluation track that measures family generalization without immediately patching router rules after each miss.
7. Relax the transform anchor gradually so learned layout prediction can take over where it is stable.
8. Only after that, consider controlled boolean subtraction support.
