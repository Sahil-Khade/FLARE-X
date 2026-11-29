# Model Checkpoints

> **Important:** `.pth` checkpoint files are excluded from this repository via `.gitignore`
> because they are large binary files. You must generate them locally before running inference.

## Why checkpoints are excluded

Each `PneumoniaCNN` checkpoint ranges from ~0.4 MB (28×28) to ~1.9 MB (128×128) in `float32`.
Storing many experiment seeds in Git would bloat the repository unnecessarily.

## Generating checkpoints

Run either of the following commands from the project root to produce a trained model:

```bash
# Default resolution (28×28) — fast, ~5 min on CPU
python scripts/train_final.py --seed 42 --rounds 10 --scenario defended

# 128×128 resolution — higher capacity, ~20 min on CPU
python scripts/train_final.py --seed 42 --rounds 10 --scenario defended --resolution 128
```

The training script saves:
- `models/best_model.pth` — best validation-accuracy checkpoint
- `models/best_model_meta.json` — architecture metadata (resolution, accuracy, detector config)
- `models/final_model.pth` — last-round checkpoint
- `experiments/results/<scenario>/` — per-round metrics CSV and event log

## Which checkpoint the API uses

`backend/app/config.py → get_selected_final_model()` selects `best_model.pth` over `final_model.pth`
when both exist. The API reads `best_model_meta.json` to know the resolution and validates that the
checkpoint architecture (presence of `conv3.weight`) matches the recorded resolution; a mismatch
returns HTTP 503 instead of silently producing wrong predictions.

## Architecture summary

| Resolution | Conv blocks | Total params | FC head params |
|-----------|-------------|-------------|----------------|
| 28 × 28   | 2 (conv1, conv2) | 105,346 | 100,546 |
| 64 × 64   | 2 (conv1, conv2) | 105,346 | 100,546 |
| 128 × 128 | 3 (conv1, conv2, conv3) | 494,274 | 100,546 |

The poisoning detector's FC head slice always uses the last **100,546 parameters** regardless
of resolution, ensuring the blended-cosine signal targets fc1+fc2 layers only.

## Experiment checkpoints

The committed `experiments/ganache_run/best_model_meta.json` records the metadata for
seed 42, defended scenario, 10 rounds, 28×28 resolution (accuracy 86.54%).
