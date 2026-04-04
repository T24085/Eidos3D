# Data Sync

This project uses two separate sync paths:

- GitHub for code
- OneDrive for generated data, processed datasets, models, and outputs

GitHub does **not** include the training data or model checkpoints because those paths are intentionally ignored in [.gitignore](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\.gitignore).

## What GitHub Includes

When you clone or pull [T24085/Eidos3D](https://github.com/T24085/Eidos3D), you get:

- source code
- configs
- tests
- docs
- UI code

You do **not** get:

- generated STL datasets
- processed `.pt` dataset artifacts
- trained model checkpoints
- eval outputs
- generated previews

## What Must Sync Through OneDrive

To continue work from another computer without rebuilding everything, make sure OneDrive fully syncs these folders:

- [data](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data)
- [outputs\models](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models)
- [outputs\eval](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval)

The most important files are:

- [primitive_metadata.csv](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\metadata\primitive_metadata.csv)
- [primitive_dataset.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\processed\primitive_dataset.pt)
- [primitive_model.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models\primitive_model.pt)
- [composite_metadata.csv](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\metadata\composite_metadata.csv)
- [composite_dataset.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data\composite\processed\composite_dataset.pt)
- [composite_model.pt](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models\composite_model.pt)

## Moving To Another Computer

1. Let OneDrive finish syncing [MachineLearningDesign](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign) on the current machine.
2. On the other computer, sign into the same OneDrive account.
3. Wait for the same project folder to finish syncing locally.
4. Pull the latest code if needed:

```bash
git pull origin main
```

5. Verify the key dataset and checkpoint files exist before starting work.

## Quick Verification

On the other machine, these commands are enough to confirm the important files are present:

```powershell
Test-Path data\processed\primitive_dataset.pt
Test-Path outputs\models\primitive_model.pt
Test-Path data\composite\processed\composite_dataset.pt
Test-Path outputs\models\composite_model.pt
```

Each command should return `True`.

## If OneDrive Is Not Reliable Enough

If you want a backup handoff method, manually archive these folders before leaving one machine and copy them to the other:

- [data](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\data)
- [outputs\models](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\models)
- [outputs\eval](C:\Users\edchr\OneDrive\Desktop\Taylor\MachineLearningDesign\outputs\eval)

That gives you a portable snapshot of the current training state.
