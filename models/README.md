# Model Checkpoints

> **Important:** `.pth` checkpoint files are excluded from this repository via `.gitignore` because they are large binary files. Generate them locally via `scripts/train_final.py` before running X-ray inference.

## Why Checkpoints Are Excluded

Each `PneumoniaCNN` checkpoint ranges from ~0.41 MB (`28×28` / `64×64`) to ~1.89 MB (`128×128`) in `float32`. Keeping binary weights out of Git history prevents repository bloat.

## Generating Checkpoints

Run from the repository root:

```powershell
# Medium-resolution model (64x64, 2 conv blocks)
python scripts/train_final.py --size 64 --rounds 50 --patience 8 --seed 42

# High-resolution 128x128 inference model (3 conv blocks)
python scripts/train_final.py --size 128 --rounds 50 --patience 8 --seed 42
```

Useful flags: `--no-attack` (disable simulated attackers), `--no-protection` (disable `PoisonDetector`), `--local-epochs 2`, `--batch-size 32`, `--lr 0.001`.

`scripts/train_final.py` saves:
- `models/final_model_<size>.pth` — best validation-accuracy checkpoint (selected via early stopping on the validation split; test split is evaluated once at the end)
- `models/final_model_<size>_meta.json` — architecture metadata (`resolution`, `validation_accuracy`, `test_accuracy`, `sensitivity`, `specificity`, `detection_stats`)

## Which Checkpoint the API Uses

`backend/app/config.py → get_selected_final_model()` scans `models/final_model_*_meta.json`, picks the valid checkpoint with the highest `validation_accuracy`, and verifies before loading that the `state_dict` matches the recorded resolution (`conv3.weight` present iff `resolution == 128`). If missing or mismatched, `/api/predict` fails closed with HTTP `503`.

## Architecture Summary

| Resolution | Conv Blocks | Total Params | FC Head Params (`fc1 + fc2`) |
|---|---|---:|---:|
| `28 × 28` | 2 (`conv1`, `conv2`) | 105,346 | 100,546 |
| `64 × 64` | 2 (`conv1`, `conv2`) | 105,346 | 100,546 |
| `128 × 128` | 3 (`conv1`, `conv2`, `conv3`) | 494,274 | 401,602 |

`PoisonDetector.compute_head_slice_length()` computes exact `fc1 + fc2` parameter boundaries for each resolution so the head slice never bleeds into `conv3` on `128 × 128` models.

## Experiment Metadata

`experiments/ganache_run/best_model_meta.json` records metadata from the Ganache EVM simulation run (seed 42, defended scenario, 10 rounds, `28 × 28` resolution).
