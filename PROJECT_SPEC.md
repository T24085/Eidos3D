# ML-Driven 3D Shape Generator

## Overview

- **Project:** ML-driven 3D Shape Generator
- **Version roadmap:** v1 to v3
- **Primary goal:** Build a machine learning pipeline that starts by generating simple 3D printable shapes from prompts or labels, then expands into composite shapes, and later into more advanced generative 3D systems.

## 1. Product Vision

Build a modular system that can:

- generate datasets of primitive 3D shapes
- train a model to predict shape type and dimensions
- reconstruct valid 3D geometry from predictions
- export printable STL files
- later learn composite object construction
- eventually evolve toward richer 3D generation methods

This is not a "train one giant magical model" project.

This is a staged engineering system with four core parts:

1. Dataset generator
2. ML training pipeline
3. Geometry reconstruction engine
4. Inference and export pipeline

## 2. Development Philosophy

### Core Principle

Use ML for decision-making and structured generation, not for raw uncontrolled mesh output at the beginning.

### Why

Direct mesh generation is much harder to train, debug, and export cleanly. For early success, split the problem like this:

- ML predicts what object should exist
- geometry code constructs how the object is built
- export code validates whether it is printable

### v1 Success Criteria

A user enters:

> make a short wide cylinder

The system returns:

- predicted type: cylinder
- predicted radius and height
- newly generated STL file
- optional preview image

That is the first real win.

## 3. Version Roadmap

### v1 - Primitive Shape Generator

Train on basic primitives and generate valid STL from prompt or label.

### v2 - Composite Shape Generator

Predict sequences of operations such as add, subtract, translate, and scale.

### v3 - Advanced Shape Learning

Explore voxel, implicit field, or latent 3D generation methods.

## 4. Technical Stack

### Language

- Python 3.11+

### Core Libraries

- PyTorch
- NumPy
- pandas
- scikit-learn
- trimesh
- matplotlib
- pydantic
- typer or argparse
- pytest

### Optional Later

- cadquery
- open3d
- pyrender
- sentence-transformers
- plotly
- wandb

## 5. Repository Structure

Use this structure:

```text
ml-shape-generator/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── configs/
│   ├── dataset_config.yaml
│   ├── train_config.yaml
│   ├── inference_config.yaml
│   └── composite_config.yaml
│
├── data/
│   ├── raw/
│   ├── metadata/
│   ├── previews/
│   ├── stl/
│   ├── processed/
│   └── composite/
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_training_debug.ipynb
│   └── 03_inference_checks.ipynb
│
├── src/
│   ├── data_generation/
│   │   ├── generate_primitives.py
│   │   ├── generate_composite_shapes.py
│   │   ├── preview_renderer.py
│   │   └── shape_factories.py
│   │
│   ├── preprocessing/
│   │   ├── build_dataset.py
│   │   ├── text_encoder.py
│   │   ├── param_normalizer.py
│   │   └── split_data.py
│   │
│   ├── models/
│   │   ├── primitive_param_net.py
│   │   ├── prompt_encoder_net.py
│   │   ├── composite_sequence_net.py
│   │   └── losses.py
│   │
│   ├── training/
│   │   ├── train_primitives.py
│   │   ├── train_composite.py
│   │   ├── evaluate.py
│   │   └── trainer_utils.py
│   │
│   ├── geometry/
│   │   ├── primitive_builder.py
│   │   ├── composite_builder.py
│   │   ├── mesh_validator.py
│   │   └── stl_exporter.py
│   │
│   ├── inference/
│   │   ├── generate_from_prompt.py
│   │   ├── generate_from_label.py
│   │   └── pipeline.py
│   │
│   ├── schemas/
│   │   ├── metadata_schema.py
│   │   ├── composite_schema.py
│   │   └── prediction_schema.py
│   │
│   └── utils/
│       ├── config_loader.py
│       ├── logging_utils.py
│       ├── file_utils.py
│       ├── random_utils.py
│       └── constants.py
│
├── outputs/
│   ├── models/
│   ├── predictions/
│   ├── generated_stl/
│   ├── eval/
│   └── logs/
│
└── tests/
    ├── test_shape_factories.py
    ├── test_primitive_builder.py
    ├── test_dataset_generation.py
    ├── test_preprocessing.py
    ├── test_inference_pipeline.py
    └── test_mesh_validator.py
```

## 6. Core Data Design

### 6.1 Primitive Metadata Schema

Each primitive sample should store:

```json
{
  "id": "primitive_000001",
  "shape_type": "cylinder",
  "prompt": "short wide cylinder",
  "params": {
    "radius": 12.5,
    "height": 8.0
  },
  "normalized_params": {
    "radius": 0.62,
    "height": 0.24
  },
  "stl_path": "data/stl/primitive_000001.stl",
  "preview_path": "data/previews/primitive_000001.png",
  "valid_mesh": true
}
```

### 6.2 Parameter Strategy

Because different shapes use different parameters, use a shared parameter vector with unused values masked.

Recommended shared vector:

```text
[width, height, depth, radius, inner_radius, outer_radius, thickness, top_radius]
```

And a parameter mask:

```json
{
  "shape_type": "cylinder",
  "param_mask": [0, 1, 0, 1, 0, 0, 0, 0]
}
```

This makes training easier because every sample has the same output length.

## 7. Supported Primitive Shapes in v1

Implement these first:

- cube
- rectangular prism
- cylinder
- cone
- sphere
- torus
- pyramid
- wedge

### Shape Parameter Definitions

#### Cube

- width

#### Rectangular Prism

- width
- height
- depth

#### Cylinder

- radius
- height

#### Cone

- radius
- height

#### Sphere

- radius

#### Torus

- outer_radius
- inner_radius

#### Pyramid

- width
- depth
- height

#### Wedge

- width
- depth
- height

## 8. Prompt Generation Strategy

The dataset should not just store geometry. It should also generate training prompts.

### Example Prompt Templates

For a cylinder:

- cylinder
- short cylinder
- tall cylinder
- wide cylinder
- narrow tall cylinder
- small cylinder
- large cylinder

For a cube:

- cube
- small cube
- large cube

For a prism:

- rectangular block
- wide rectangular prism
- tall box

### Rule

Each generated sample should include 1 to 3 prompt variants.

This gives the model a better mapping between language and geometry.

## 9. Milestones

### Milestone 1 - Foundation Setup

Codex should create:

- project scaffold
- requirements
- config system
- logging
- base schemas
- test harness

#### Deliverables

- repository bootstrapped
- clean imports
- command entrypoints
- tests run without failure

### Milestone 2 - Primitive Dataset Generator

Codex should create:

- shape factories
- primitive STL generator
- prompt generation logic
- metadata writer
- preview image renderer
- mesh validation

#### Deliverables

- generate at least 1,000 primitive samples locally
- save STL, PNG, JSON, and CSV metadata
- validate all meshes before saving

#### Command Target

```bash
python -m src.data_generation.generate_primitives --count 1000
```

### Milestone 3 - Preprocessing Pipeline

Codex should create:

- metadata loader
- parameter normalization
- shape encoding
- prompt encoding
- train and validation split

#### Deliverables

- processed dataset saved for PyTorch
- reproducible splits
- normalization stats persisted to disk

#### Command Target

```bash
python -m src.preprocessing.build_dataset
```

### Milestone 4 - Primitive ML Model

Codex should create:

- baseline prompt-to-parameters model
- classifier head for shape type
- regression head for shared parameter vector
- masked loss for unused parameters

#### Deliverables

- model trains end-to-end
- checkpoint saving
- evaluation metrics
- loss curves

#### Command Target

```bash
python -m src.training.train_primitives
```

### Milestone 5 - Inference Pipeline

Codex should create:

- prompt input script
- model loading
- prediction decoding
- geometry reconstruction
- STL export
- preview render

#### Deliverables

- user types a prompt
- pipeline outputs STL
- logs predicted shape and dimensions

#### Command Target

```bash
python -m src.inference.generate_from_prompt --prompt "short wide cylinder"
```

### Milestone 6 - Composite Shape Dataset

Codex should create:

- operation sequence schema
- composite generator
- operation executor
- metadata export

#### Deliverables

- at least 500 to 5,000 composite examples
- operation-based object definitions
- simple boolean operations supported

### Milestone 7 - Composite Model

Codex should create:

- operation-sequence prediction model
- tokenized action vocabulary
- sequence decoding logic
- object reconstruction from sequence output

#### Deliverables

- prompt-to-operation-sequence pipeline working for simple cases

## 10. Detailed File Responsibilities

### `src/data_generation/shape_factories.py`

Purpose:

- define functions to build primitive meshes

Functions:

- `make_cube(width)`
- `make_rect_prism(width, height, depth)`
- `make_cylinder(radius, height)`
- `make_cone(radius, height)`
- `make_sphere(radius)`
- `make_torus(outer_radius, inner_radius)`
- `make_pyramid(width, depth, height)`
- `make_wedge(width, depth, height)`

Requirements:

- return trimesh mesh objects
- ensure watertight mesh where possible
- center geometry at origin unless configured otherwise

### `src/data_generation/generate_primitives.py`

Purpose:

- generate randomized primitive dataset

Responsibilities:

- read dataset config
- sample shape type
- randomize valid dimensions
- generate prompt text
- build mesh
- validate mesh
- export STL
- optionally render preview
- save metadata row

CLI flags:

- `--count`
- `--seed`
- `--output-dir`
- `--render-previews`

### `src/data_generation/preview_renderer.py`

Purpose:

- create preview PNG from mesh

Responsibilities:

- render basic orthographic or perspective preview
- save transparent or white background
- optionally render multiple angles later

### `src/preprocessing/param_normalizer.py`

Purpose:

- normalize parameter vectors for training

Responsibilities:

- fit min/max or z-score stats
- transform shared parameter vectors
- inverse-transform model outputs at inference time
- persist normalization state to disk

### `src/preprocessing/text_encoder.py`

Purpose:

- convert prompts into model inputs

v1 options:

- bag-of-words
- token index vocab
- simple learned embeddings

v2 options:

- sentence-transformers

Recommendation:

Start simple with a tiny vocab or tokenizer.

### `src/preprocessing/build_dataset.py`

Purpose:

- convert metadata into training-ready tensors

Responsibilities:

- load metadata JSON or CSV
- build prompt inputs
- encode shape labels
- build masked parameter vectors
- split train and validation sets
- save serialized dataset objects

### `src/models/primitive_param_net.py`

Purpose:

- baseline neural network for primitive prediction

Architecture:

- text embedding or input encoder
- shared hidden layers
- classification head for shape type
- regression head for parameter vector

Outputs:

- `shape_logits`
- `param_vector_pred`

### `src/models/losses.py`

Purpose:

- define custom losses

Functions:

- `shape_classification_loss`
- `masked_param_regression_loss`
- `combined_loss`

Important:

Unused parameters must not contribute to regression loss.

### `src/training/train_primitives.py`

Purpose:

- full training entrypoint

Responsibilities:

- load config
- load dataset
- initialize model
- run training loop
- evaluate per epoch
- save best checkpoint
- save metrics to outputs

Metrics:

- shape classification accuracy
- parameter MAE
- per-shape parameter MAE
- valid STL regeneration rate during eval

### `src/training/evaluate.py`

Purpose:

- run offline evaluation and report metrics

Responsibilities:

- compute losses on validation set
- rebuild meshes from predictions
- validate output mesh geometry
- write metrics report

### `src/geometry/primitive_builder.py`

Purpose:

- deterministic reconstruction of primitive geometry from predicted values

Responsibilities:

- convert predicted class plus params to real mesh
- clamp invalid values
- enforce min and max dimension rules
- rebuild mesh using factory functions

This file is one of the most important in the project.

### `src/geometry/mesh_validator.py`

Purpose:

- ensure exported meshes are usable

Checks:

- mesh exists
- non-empty vertices and faces
- positive dimensions
- watertight if required
- no NaN or inf
- reasonable triangle count
- bounding box within allowed size

### `src/geometry/stl_exporter.py`

Purpose:

- save reconstructed mesh to STL

Responsibilities:

- export to given path
- handle file naming
- write optional metadata sidecar

### `src/inference/generate_from_prompt.py`

Purpose:

- single command for generation from user prompt

Flow:

1. load model
2. load tokenizer or encoder
3. load normalization stats
4. run prediction
5. decode shape and params
6. rebuild mesh
7. validate mesh
8. export STL
9. render preview
10. print result summary

### `src/schemas/metadata_schema.py`

Purpose:

- enforce structure of saved primitive data

Use pydantic models for:

- primitive sample metadata
- parameter vectors
- training records

### `src/data_generation/generate_composite_shapes.py`

Purpose:

- build dataset for phase 2

Composite operations:

- add_cube
- add_cylinder
- add_sphere
- subtract_cylinder
- translate
- scale

Each sample stores an ordered list of operations plus final STL.

### `src/geometry/composite_builder.py`

Purpose:

- reconstruct composite geometry from operation sequences

Responsibilities:

- parse ordered operations
- apply transforms
- apply add and subtract logic
- return final mesh

Note: boolean ops can be tricky depending on backend. Start simple.

### `src/models/composite_sequence_net.py`

Purpose:

- model that predicts operation sequences

Suggested approach:

- treat operations as a token sequence
- start with a small controlled vocabulary
- train only on short sequences first

## 11. Data Generation Rules

### Primitive Parameter Ranges

Use bounded ranges so outputs stay printable and realistic.

Example defaults:

- width: 5 to 60 mm
- height: 5 to 80 mm
- depth: 5 to 60 mm
- radius: 3 to 30 mm
- inner_radius: 2 to 20 mm
- outer_radius: 5 to 30 mm

### Constraints

- outer_radius > inner_radius
- no zero or negative dimensions
- minimum wall thickness where relevant
- keep objects centered and clean

### Distribution

Do not sample everything uniformly forever. Add bias toward common useful sizes.

For example:

- more medium-sized objects
- fewer extreme outliers

## 12. Training Design

### v1 Model Design

Keep it simple.

#### Input

Prompt text or structured label

#### Encoder

- embedding layer
- average pooled embeddings
- or MLP on one-hot encoded descriptors

#### Heads

- head 1: shape classification
- head 2: parameter regression

#### Loss

```text
total_loss = classification_loss + alpha * masked_regression_loss
```

Recommended:

- start with `alpha = 1.0`
- tune later

#### Validation Metrics

- classification accuracy
- parameter MAE
- exact valid mesh rebuild rate
- prompt inference examples written to report

## 13. Composite Generation Design

### Why Composite Comes After Primitives

Because primitives teach:

- geometry basics
- prompt mapping
- numeric stability

Composite objects teach:

- composition
- boolean subtraction
- sequence logic
- location and scaling

### Composite Sample Example

```json
{
  "id": "composite_000031",
  "prompt": "square base with a hole in the middle",
  "operations": [
    {
      "op": "add_cube",
      "params": { "width": 30, "height": 8, "depth": 30 },
      "transform": { "x": 0, "y": 0, "z": 0 }
    },
    {
      "op": "subtract_cylinder",
      "params": { "radius": 6, "height": 10 },
      "transform": { "x": 0, "y": 0, "z": 0 }
    }
  ],
  "stl_path": "data/composite/stl/composite_000031.stl"
}
```

### v2 Scope

Only support short sequences first:

- 2 to 5 operations max

## 14. Testing Requirements

Codex should create tests for:

### Shape Generation

- each shape factory returns a mesh
- dimensions approximately match requested values

### Dataset Generation

- metadata written
- STL file created
- preview written if enabled

### Preprocessing

- prompt encoding stable
- parameter normalization reversible

### Training

- model forward pass shape matches expectations
- masked loss ignores unused params

### Inference

- prompt -> prediction -> STL pipeline completes successfully

### Validation

- bad meshes are caught
- invalid params are clamped or rejected

## 15. Config Files

### `configs/dataset_config.yaml`

Should include:

- output directories
- primitive counts
- shape probabilities
- parameter ranges
- preview toggle
- random seed

### `configs/train_config.yaml`

Should include:

- batch size
- learning rate
- epochs
- hidden size
- train and validation split
- loss weights
- checkpoint frequency

### `configs/inference_config.yaml`

Should include:

- model checkpoint path
- normalization stats path
- output dir
- preview toggle

## 16. CLI Commands

### Generate Primitives

```bash
python -m src.data_generation.generate_primitives --count 10000 --render-previews
```

### Build Dataset

```bash
python -m src.preprocessing.build_dataset
```

### Train Primitive Model

```bash
python -m src.training.train_primitives
```

### Evaluate

```bash
python -m src.training.evaluate
```

### Infer From Prompt

```bash
python -m src.inference.generate_from_prompt --prompt "tall narrow cylinder"
```

### Generate Composite Dataset

```bash
python -m src.data_generation.generate_composite_shapes --count 5000
```

### Train Composite Model

```bash
python -m src.training.train_composite
```

## 17. Acceptance Criteria by Stage

### v1 Acceptance Criteria

Project is successful if it can:

- generate a primitive dataset
- train a primitive model
- take a prompt and output a valid STL
- achieve decent prompt-to-shape consistency

### v2 Acceptance Criteria

Project is successful if it can:

- generate composite datasets
- reconstruct operation-driven shapes
- correctly output simple holes, bases, and stacked shapes

### v3 Acceptance Criteria

Project is successful if it can:

- experiment with more expressive 3D learning
- keep STL export and validation modular

## 18. Important Engineering Guardrails

Tell Codex to follow these rules:

### Rule 1

Do not overcomplicate the first model.

### Rule 2

Keep geometry building deterministic.

### Rule 3

Never trust raw predictions directly. Clamp and validate them.

### Rule 4

Every stage should produce inspectable artifacts:

- STL
- metadata
- logs
- previews

### Rule 5

Prefer modular functions over giant scripts.

### Rule 6

Every data sample should be reproducible from metadata.

## 19. Known Risks

### Risk: Boolean Operations Are Unstable

Mitigation:

- keep composite ops simple at first
- document backend limitations
- allow fallback strategies

### Risk: Prompt Variety Too Small

Mitigation:

- generate multiple prompt templates per shape
- later add synonym expansion

### Risk: Model Predicts Impossible Parameters

Mitigation:

- clamp outputs
- use masks
- validate after reconstruction

### Risk: Different Shapes Need Different Param Sets

Mitigation:

- use shared parameter vector plus masks

## 20. Codex Prompt

```text
Build a modular Python project called ml-shape-generator.

Goal:
Create a machine learning pipeline that starts with primitive 3D shape generation and later expands to composite shape generation. The system should generate STL files for 3D-printable objects based on simple prompts or structured labels.

Use:
- Python 3.11+
- PyTorch
- trimesh
- pandas
- numpy
- scikit-learn
- pydantic
- pytest

Architecture requirements:
1. Create a clean project structure with modules for:
   - data_generation
   - preprocessing
   - models
   - training
   - geometry
   - inference
   - schemas
   - utils
2. Add configs, tests, outputs, and data folders.

Primitive dataset requirements:
1. Support these primitive shapes:
   - cube
   - rectangular prism
   - cylinder
   - cone
   - sphere
   - torus
   - pyramid
   - wedge
2. Generate randomized samples with bounded printable dimensions.
3. Export each sample as an STL file.
4. Save JSON and CSV metadata for each sample.
5. Generate a text prompt for each sample, such as:
   - "small cube"
   - "tall cylinder"
   - "wide rectangular prism"
6. Optionally render preview PNG images.
7. Validate generated meshes before saving.

Metadata requirements:
1. Each sample should include:
   - id
   - shape_type
   - prompt
   - params
   - shared parameter vector
   - parameter mask
   - stl_path
   - preview_path
   - valid_mesh
2. Use pydantic schemas to validate metadata structure.

Preprocessing requirements:
1. Build a preprocessing pipeline that:
   - loads metadata
   - encodes prompts
   - encodes shape labels
   - normalizes parameter vectors
   - splits into train and validation sets
2. Persist normalization stats for inference reuse.

Model requirements for v1:
1. Create a baseline PyTorch model that predicts:
   - shape class
   - parameter vector
2. Use:
   - a simple text encoder or tokenizer
   - a shared backbone
   - a classification head
   - a regression head
3. Use a masked regression loss so unused parameters do not contribute to loss.

Geometry requirements:
1. Implement deterministic geometry reconstruction from predicted shape class and params.
2. Clamp invalid predicted dimensions to safe ranges.
3. Rebuild a valid mesh from predictions.
4. Validate the mesh before export.
5. Export generated results to STL.

Training requirements:
1. Create a training script that:
   - loads processed data
   - trains the model
   - evaluates per epoch
   - saves best checkpoints
   - logs metrics
2. Report:
   - classification accuracy
   - parameter MAE
   - per-shape metrics
   - valid mesh reconstruction rate

Inference requirements:
1. Create a CLI command that accepts a prompt.
2. Run the trained model.
3. Decode shape class and params.
4. Reconstruct the mesh.
5. Export an STL file.
6. Optionally render a preview image.
7. Print a human-readable summary of the prediction.

Composite phase requirements:
1. Add a second dataset generator for composite shapes using ordered operation sequences.
2. Support operations like:
   - add_cube
   - add_cylinder
   - add_sphere
   - subtract_cylinder
   - translate
   - scale
3. Save operation sequences in structured metadata.
4. Implement a composite builder that reconstructs final meshes from these operations.
5. Add a placeholder model for sequence prediction in a separate module.

Testing requirements:
1. Add pytest coverage for:
   - primitive shape generation
   - mesh validation
   - metadata writing
   - preprocessing
   - model forward pass
   - masked loss
   - inference pipeline

CLI requirements:
Support these commands:
- generate primitives
- build dataset
- train primitives
- evaluate
- generate from prompt
- generate composite dataset
- train composite

Coding style requirements:
- modular
- readable
- documented
- extendable
- no giant scripts
- no unnecessary complexity
- prioritize a working baseline

Also create:
- README with setup and usage
- requirements.txt
- pyproject.toml
- example config files
- example outputs folder structure
```

## 21. Best Practical First Build Order

This is the recommended order:

### Step 1

Build the repo structure and primitive shape factories.

### Step 2

Build the primitive dataset generator and make 500 samples.

### Step 3

Inspect generated STLs and metadata.

### Step 4

Build preprocessing and the primitive model.

### Step 5

Train on small data first.

### Step 6

Build inference and STL output from prompt.

### Step 7

Only then move to composites.

## 22. Recommended First Milestone Target

Start with v1 only:

> Build v1 only: primitive dataset generation, primitive model training, prompt-to-STL inference.

Do not try to build composite generation in the first pass unless you want a much messier start.

## 23. Post-Build Review Checklist

After the first build, review:

- Are the STLs actually opening correctly?
- Are the dimensions sensible?
- Does the metadata look clean?
- Does "tall cylinder" actually give a taller cylinder than "short cylinder"?
- Are invalid shapes being clamped safely?
- Is the code modular enough to extend?

That review phase matters a lot.

## 24. Smart Expansion Ideas After v1

After primitives work, the next best upgrades are:

- add more prompt vocabulary
- add more useful printable objects
- add composite boolean operations
- add a tiny UI
- add batch generation
- add shape previews in browser
- add "save generated sample back into training data" workflow
