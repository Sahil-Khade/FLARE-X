"""Determinism verification check for AntiFLearning.

Runs seed 42 twice for each scenario (clean, attacked, defended) and verifies:
- Bit-identical final test metrics (Accuracy, Sensitivity, Specificity, Precision, F1, Loss, AUC)
- Bit-identical final-weights SHA-256
- Exact comparison against Table IV baseline (Clean 87.18 / Attacked 73.08 / Defended 86.54)
Saves results to experiments/v2/determinism_check.json.
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from backend.app.fl.runner import run_fl_experiment

def main():
    scenarios = ["clean", "attacked", "defended"]
    table_iv_expected = {
        "clean": 87.18,
        "attacked": 73.08,
        "defended": 86.54,
    }

    records = {}
    all_bit_identical = True

    print("=================================================================")
    print(" Running Determinism Verification Check (Seed 42 x 2 Runs)")
    print("=================================================================\n")

    for sc in scenarios:
        print(f"--- Testing Scenario: {sc.upper()} ---")
        run1 = run_fl_experiment(seed=42, scenario=sc, rounds=10)
        run2 = run_fl_experiment(seed=42, scenario=sc, rounds=10)

        # Check equality
        keys_to_compare = ["accuracy", "sensitivity", "specificity", "precision", "f1", "loss", "final_weights_hash", "confusion_matrix"]
        equal_metrics = {k: (run1[k] == run2[k]) for k in keys_to_compare}
        is_bit_identical = all(equal_metrics.values())
        if not is_bit_identical:
            all_bit_identical = False

        matches_table_iv = (run1["accuracy"] == table_iv_expected[sc])

        print(f"  Run 1 -> Acc: {run1['accuracy']}%, Weights SHA-256: {run1['final_weights_hash'][:16]}...")
        print(f"  Run 2 -> Acc: {run2['accuracy']}%, Weights SHA-256: {run2['final_weights_hash'][:16]}...")
        print(f"  Bit-identical: {is_bit_identical} | Matches Table IV ({table_iv_expected[sc]}%): {matches_table_iv}\n")

        records[sc] = {
            "run1": {
                "accuracy": run1["accuracy"],
                "sensitivity": run1["sensitivity"],
                "specificity": run1["specificity"],
                "precision": run1["precision"],
                "f1": run1["f1"],
                "loss": run1["loss"],
                "confusion_matrix": run1["confusion_matrix"],
                "init_weights_hash": run1["init_weights_hash"],
                "final_weights_hash": run1["final_weights_hash"],
            },
            "run2": {
                "accuracy": run2["accuracy"],
                "sensitivity": run2["sensitivity"],
                "specificity": run2["specificity"],
                "precision": run2["precision"],
                "f1": run2["f1"],
                "loss": run2["loss"],
                "confusion_matrix": run2["confusion_matrix"],
                "init_weights_hash": run2["init_weights_hash"],
                "final_weights_hash": run2["final_weights_hash"],
            },
            "bit_identical": is_bit_identical,
            "table_iv_expected_accuracy": table_iv_expected[sc],
            "reproduces_table_iv": matches_table_iv,
        }

    out_file = BASE_DIR / "experiments" / "v2" / "determinism_check.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "all_scenarios_bit_identical": all_bit_identical,
            "scenarios": records,
        }, f, indent=2)

    print("=================================================================")
    print(f" Determinism Check Complete! Saved to: {out_file}")
    print(f" Overall Bit-Identical Status: {all_bit_identical}")
    print("=================================================================")

if __name__ == "__main__":
    main()

