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
- layout report: [evaluate_composite_layouts.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\evaluate_composite_layouts.py)
- config: [composite_config.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config.yaml)
- variation config: [composite_config_variation_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_variation_focus.yaml)
- family-focus config: [composite_config_family_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_family_focus.yaml)

Current composite dataset:

- `9,008` samples in [data/composite/metadata/composite_metadata.csv](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\metadata\composite_metadata.csv)
- matching STL files in [data/composite/stl](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\stl)
- processed artifact in [composite_dataset.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\processed\composite_dataset.pt)

Current composite artifact split:

- train prompts after augmentation: `16,278`
- base train samples before augmentation: `5,426`
- validation prompts: `1,386`
- held-out prompts: `2,196`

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
  - family-specific normalized structure target vector for bridge clearance, support span, top span, and top clearance
- training signal:
  - token sequence inputs
  - lexical prompt feature inputs
  - train-split prompt augmentation using alternate in-family prompts
  - heavier loss weighting on composite layout fields (`x`, `y`, `z`) and scale fields (`sx`, `sy`, `sz`)
  - auxiliary structure loss on recipe-relevant layout targets only
- scope: additive recipes only
- held-out prompt rows are excluded from training and validation

Current composite dataset report:

- JSON: [composite_dataset_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_dataset_report.json)
- Markdown: [composite_dataset_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_dataset_report.md)
- Prompt evaluation JSON: [composite_prompt_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_prompt_report.json)
- Prompt evaluation Markdown: [composite_prompt_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_prompt_report.md)
- Held-out prompt evaluation JSON: [composite_heldout_prompt_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_heldout_prompt_report.json)
- Held-out prompt evaluation Markdown: [composite_heldout_prompt_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_heldout_prompt_report.md)
- Failure summary JSON: [composite_failure_summary.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_failure_summary.json)
- Failure summary Markdown: [composite_failure_summary.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_failure_summary.md)

Current composite report highlights:

- sample count: `8,040`
- valid rebuild rate: `1.0`
- mean extent: about `42.6475`
- layout variants now present in the artifact:
  - `canonical`: `4,733`
  - `right_shifted`: `661`
  - `left_shifted`: `632`
  - `rear_shifted`: `582`
  - `front_shifted`: `575`
  - `wide_span`: `199`
  - `narrow_span`: `178`

Current composite training result:

- validation token accuracy remains about `0.9927`
- validation exact sequence accuracy reaches about `0.9744` on the current harder split
- validation parameter MAE reaches about `0.0505`
- validation structure MAE reaches about `0.0435`

This is useful as a proof of pipeline correctness, and the new structure head improved held-out transform fidelity, but recipe-level generalization is still the main bottleneck.

Current composite prompt evaluation result:

- canonical prompts: `1311/1417`
- held-out prompts: `2030/2196`
- held-out recipe match rate: about `0.9244`
- held-out structure pass rate: about `0.9408`

Current composite layout evaluation result:

- held-out transform MAE: about `1.8173`
- held-out shape feature MAE: about `2.2082`
- held-out sequence match rate: about `0.9149`

Current structure-target smoke inference:

- prompt: `bridge over two spheres`
- predicted structure targets:
  - `bridge_clearance`: `0.0`
  - `support_span`: `25.0588`
- output: [bridge_over_two_spheres_20260404_152625.stl](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\generated_composite_stl\bridge_over_two_spheres_20260404_152625.stl)

Current main held-out failure pockets:

- `sphere_bridge -> capped_arch_posts`
- `sphere_bridge -> side_spheres_bar`
- `pyramid_platform -> pyramid_pair`
- `tower_bridge -> capped_arch_posts`
- `stacked_tower -> offset_blocks`
- exact sequence match rate: about `0.9437`
- structure pass rate: about `0.9949`
- evaluated canonical prompt cases: `1,173`

Current composite held-out prompt evaluation result:

- recipe match rate: about `0.9307`
- sequence signature match rate: about `0.9307`
- structure pass rate: about `0.9476`
- overall pass rate: about `0.9307`
- evaluated held-out prompt rows: `2,001`

Current composite layout evaluation result:

- layout report JSON: [composite_layout_report.json](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_layout_report.json)
- layout report Markdown: [composite_layout_report.md](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval\composite_layout_report.md)
- canonical transform feature MAE: about `1.1149`
- held-out transform feature MAE: about `2.0127`
- canonical shape feature MAE: about `1.8245`
- held-out shape feature MAE: about `2.3680`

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
- preserve recipe stabilization for structural validity, but now translate stabilized layouts back onto the model's learned composite anchor instead of zeroing placement fields outright
- validate and export the final STL

This is still intentionally conservative. It now gives the model real responsibility for composite placement without allowing free-form layout drift to break the structure.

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
- composite sequence training now weights transform and scale fields more heavily in the regression loss so layout prediction matters more than before
- composite inference now preserves learned composite layout anchors for stable recipe families, and successful decoded runs are reported as `predicted_params_layout`
- composite evaluation now includes a dedicated layout report so transform fidelity can be measured directly instead of inferred from recipe routing alone
- composite generation now emits prompt-aligned spatial variants, including left/right/front/back shifts and wide/narrow span variants for paired layouts
- composite metadata now records `layout_variant`, and the dataset report now tracks layout-variant counts
- the repo now includes [composite_config_variation_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_variation_focus.yaml) so future composite chunks can intentionally bias toward non-canonical layouts
- the repo now includes [composite_config_family_focus.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_family_focus.yaml) so future composite chunks can intentionally overweight the families that dominate the held-out failure report
- spatial variation wording for non-offset families now uses `positioned toward ...` instead of `shifted toward ...` to reduce cross-talk with the `offset_blocks` family
- the prompt library now includes stronger training phrasing around ambiguous bridge/post families such as `sphere_bridge`, `cylinder_bridge`, `arch_posts`, and `stepped_pyramid_bridge`
- the repo now includes [analyze_composite_failures.py](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\src\training\analyze_composite_failures.py) so held-out misses can be summarized by confusion pair and prompt cluster after each retrain
- the latest narrow geometry-contrast pass expanded the composite dataset to `9,008` rows and the harder held-out prompt surface to `2,196` cases while keeping held-out pass rate a little above `0.924`
- the repo now includes [composite_config_geometry_contrast.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config_geometry_contrast.yaml) for narrow bridge/platform contrast generation with mostly canonical layouts
- recipe-conditioned composite training was tested as an experimental path, but it regressed held-out generalization and is now disabled by default in [composite_config.yaml](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\configs\composite_config.yaml)
- the current main held-out confusion clusters are `sphere_bridge -> side_spheres_bar`, `sphere_bridge -> capped_arch_posts`, `pyramid_platform -> pyramid_pair`, `capped_arch_posts -> tower_bridge`, and `tower_bridge -> stacked_tower`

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
- composite inference still depends on recipe templates and structural stabilization even though learned layout anchors are now preserved
- the current composite model has learned the current recipe family, but that family is still not diverse enough to claim robust generalization
- the held-out split is still recipe-family constrained rather than a broader external prompt distribution
- the current 21-family split remains usefully hard, but further routing changes are now showing diminishing returns
- the variation-focused chunk materially increased the non-canonical share of the dataset, but canonical layouts still dominate the corpus overall
- recipe-conditioned training is available as an experiment in code, but the current default baseline does not enable it because it hurt held-out behavior
- the remaining held-out misses are still concentrated in a smaller set of bridge/platform confusions, especially `sphere_bridge -> side_spheres_bar`, `sphere_bridge -> capped_arch_posts`, `pyramid_platform -> pyramid_pair`, and the nearby capped/tower variants
- the current dominant bridge-family structure error is still `bridge does not clear the spheres`, which means the next gains will likely come from stronger learned vertical-layout cues in the model itself rather than more prompt balancing or decode rules alone

## Recommended Next Steps

Priority order:

1. Lock in this v1 baseline and keep the current checkpoint as a known-good milestone.
2. Grow the primitive dataset further in adjective-focused and balanced chunks.
3. Keep using the contrast evaluator after retraining to catch prompt regressions early.
4. Add more prompt templates and synonym coverage without exploding ambiguity.
5. Keep the new layout report in the training loop so future composite changes are measured on placement fidelity, not only recipe accuracy.
6. Use the failure summary after each retrain so the next dataset pass targets the actual remaining bridge/platform confusion clusters.
7. Continue growing the composite corpus with variation-focused chunks, but keep tuning phrasing and family balance instead of only increasing raw count.
8. Only after those clusters are smaller, consider relaxing the transform anchor further or adding controlled boolean subtraction support.
