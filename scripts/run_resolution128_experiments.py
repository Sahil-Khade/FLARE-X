"""Task 4: 128 px experiments for AntiFLearning.

Runs:
1. Defended scenario at 128 px with:
   (a) NEW dynamic layer boundary (401,602 params, head_param_count=None)
   (b) OLD fixed slice (100,546 params, head_param_count=100546)
   Across seeds 42-46 (10 rounds).
   Reports: accuracy, sensitivity, specificity, and attackers caught/excluded per round.
   Shows whether the architecture boundary fix changes detection or aggregation behavior.

2. Clean and Attacked scenarios at 128 px across seeds 42-46 (10 rounds).
   Saves complete benchmark to experiments/v2/resolution128.json.

3. Stateless-gate ablation at 128 px (Full AntiFLearning vs Stateless Gate, seeds 42-46).
   Saves to experiments/v2/resolution128_ablation.json.

Hyperparameters:
- Uses batch_size=32, local_epochs=1, lr=0.001 (matching the 10-round benchmark standard in runner.py;
  note: scripts/train_final.py uses local_epochs=2, batch_size=32, lr=0.001 for production training).
"""

import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np

# Force unbuffered output
print = functools.partial(print, flush=True)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from backend.app.fl.runner import run_fl_experiment


def compute_sample_stats(values: List[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    n = len(vals)
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    return {
        "mean": round(mean_val, 4),
        "sample_std": round(std_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
    }


def run_128px_experiments(seeds: List[int], output_json: Path, output_ablation_json: Path):
    print("=" * 75)
    print(f" Task 4: 128 px Resolution Experiments (Seeds {seeds}, 10 rounds)")
    print("=" * 75)

    malicious_ids = [3, 7]
    
    # 1. Compare NEW vs OLD head slice on defended scenario
    print("\n--- Running Defended 128 px: NEW (401,602) vs OLD (100,546) Head Slice ---")
    defended_new_runs = []
    defended_old_runs = []
    head_slice_comparison = []

    for s in seeds:
        print(f"\nSeed {s}:")
        # (a) New dynamic boundary
        t0 = time.time()
        res_new = run_fl_experiment(
            seed=s,
            scenario="defended",
            resolution=128,
            head_param_count=None,  # Dynamic -> 401,602
            rounds=10,
        )
        t_new = time.time() - t0
        defended_new_runs.append(res_new)
        print(f"  NEW (401,602) -> Acc: {res_new['accuracy']:5.2f}% | Sens: {res_new['sensitivity']:5.2f}% | Spec: {res_new['specificity']:5.2f}% ({t_new:.1f}s)")

        # (b) Old fixed slice
        t0 = time.time()
        res_old = run_fl_experiment(
            seed=s,
            scenario="defended",
            resolution=128,
            head_param_count=100546,  # Old hardcoded slice
            rounds=10,
        )
        t_old = time.time() - t0
        defended_old_runs.append(res_old)
        print(f"  OLD (100,546) -> Acc: {res_old['accuracy']:5.2f}% | Sens: {res_old['sensitivity']:5.2f}% | Spec: {res_old['specificity']:5.2f}% ({t_old:.1f}s)")

        # Extract per-round excluded clients
        new_excluded_per_round = [r["excluded_clients"] for r in res_new["per_round_logs"]]
        old_excluded_per_round = [r["excluded_clients"] for r in res_old["per_round_logs"]]

        head_slice_comparison.append({
            "seed": s,
            "new_accuracy": res_new["accuracy"],
            "old_accuracy": res_old["accuracy"],
            "accuracy_difference_new_minus_old": round(res_new["accuracy"] - res_old["accuracy"], 2),
            "new_sensitivity": res_new["sensitivity"],
            "old_sensitivity": res_old["sensitivity"],
            "sensitivity_difference_new_minus_old": round(res_new["sensitivity"] - res_old["sensitivity"], 2),
            "new_specificity": res_new["specificity"],
            "old_specificity": res_old["specificity"],
            "new_excluded_per_round": new_excluded_per_round,
            "old_excluded_per_round": old_excluded_per_round,
            "exclusions_identical": (new_excluded_per_round == old_excluded_per_round),
            "weights_hash_identical": (res_new["final_weights_hash"] == res_old["final_weights_hash"]),
        })

    # 2. Run Clean and Attacked at 128 px
    clean_runs = []
    attacked_runs = []

    print("\n--- Running Clean and Attacked 128 px ---")
    for s in seeds:
        print(f"Seed {s}: Clean...")
        res_clean = run_fl_experiment(seed=s, scenario="clean", resolution=128, rounds=10)
        clean_runs.append(res_clean)
        print(f"  Clean    -> Acc: {res_clean['accuracy']:5.2f}% | Sens: {res_clean['sensitivity']:5.2f}%")

        print(f"Seed {s}: Attacked...")
        res_att = run_fl_experiment(seed=s, scenario="attacked", resolution=128, rounds=10)
        attacked_runs.append(res_att)
        print(f"  Attacked -> Acc: {res_att['accuracy']:5.2f}% | Sens: {res_att['sensitivity']:5.2f}%")

    # Metrics summary for 128 px
    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_128 = {
        "clean": {},
        "attacked": {},
        "defended_new_head_slice_401602": {},
        "defended_old_head_slice_100546": {},
    }
    for m in metrics_list:
        summary_128["clean"][m] = compute_sample_stats([r[m] for r in clean_runs])
        summary_128["attacked"][m] = compute_sample_stats([r[m] for r in attacked_runs])
        summary_128["defended_new_head_slice_401602"][m] = compute_sample_stats([r[m] for r in defended_new_runs])
        summary_128["defended_old_head_slice_100546"][m] = compute_sample_stats([r[m] for r in defended_old_runs])

    output_data = {
        "description": "AntiFLearning 128x128 resolution experiments across Clean, Attacked, Defended (New vs Old head slice) for seeds 42-46 (n=5, 10 rounds)",
        "resolution": 128,
        "seeds": seeds,
        "rounds": 10,
        "hyperparameters": {
            "batch_size": 32,
            "local_epochs": 1,
            "lr": 0.001,
            "note": "Local epochs=1 matches the 10-round benchmark standard; train_final.py uses local_epochs=2, batch_size=32, lr=0.001."
        },
        "head_slice_behavior_comparison": head_slice_comparison,
        "summary": summary_128,
        "raw_runs": {
            "clean": clean_runs,
            "attacked": attacked_runs,
            "defended_new": defended_new_runs,
            "defended_old": defended_old_runs,
        },
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nSaved 128 px results to: {output_json}")

    # 3. Stateless-gate ablation at 128 px
    print("\n--- Running Stateless-Gate Ablation at 128 px ---")
    stateless_128_runs = []
    ablation_128_comparison = []

    for s, res_full in zip(seeds, defended_new_runs):
        print(f"Seed {s}: Stateless Gate (128 px)...")
        res_st = run_fl_experiment(
            seed=s,
            scenario="defended",
            resolution=128,
            stateless_gate=True,
            rounds=10,
        )
        stateless_128_runs.append(res_st)

        # Count attacker updates in R3-10
        malicious_ids_set = {3, 7}
        full_admitted_r3_10 = sum(
            len(set(r_log["admitted_clients"]).intersection(malicious_ids_set))
            for r_log in res_full["per_round_logs"] if r_log["round"] >= 3
        )
        stateless_admitted_r3_10 = sum(
            len(set(r_log["admitted_clients"]).intersection(malicious_ids_set))
            for r_log in res_st["per_round_logs"] if r_log["round"] >= 3
        )

        ablation_128_comparison.append({
            "seed": s,
            "full_acc": res_full["accuracy"],
            "stateless_acc": res_st["accuracy"],
            "acc_diff": round(res_full["accuracy"] - res_st["accuracy"], 2),
            "full_sens": res_full["sensitivity"],
            "stateless_sens": res_st["sensitivity"],
            "sens_diff": round(res_full["sensitivity"] - res_st["sensitivity"], 2),
            "full_attacker_updates_admitted_r3_10": full_admitted_r3_10,
            "stateless_attacker_updates_admitted_r3_10": stateless_admitted_r3_10,
        })
        print(f"  Stateless -> Acc: {res_st['accuracy']:5.2f}% | Sens: {res_st['sensitivity']:5.2f}% | R3-10 Admitted: {stateless_admitted_r3_10}")

    ablation_summary = {
        "full_antiflearning": {m: compute_sample_stats([r[m] for r in defended_new_runs]) for m in metrics_list},
        "stateless_gate": {m: compute_sample_stats([r[m] for r in stateless_128_runs]) for m in metrics_list},
    }

    ablation_output = {
        "description": "Stateless-gate ablation at 128x128 resolution across seeds 42-46 (n=5, 10 rounds)",
        "resolution": 128,
        "seeds": seeds,
        "summary": ablation_summary,
        "comparison_per_seed": ablation_128_comparison,
        "raw_runs": {
            "full": defended_new_runs,
            "stateless": stateless_128_runs,
        },
    }

    with open(output_ablation_json, "w", encoding="utf-8") as f:
        json.dump(ablation_output, f, indent=2)
    print(f"\nSaved 128 px ablation to: {output_ablation_json}")


if __name__ == "__main__":
    seeds_5 = [42, 43, 44, 45, 46]
    v2_dir = ROOT_DIR / "experiments" / "v2"
    run_128px_experiments(
        seeds_5,
        v2_dir / "resolution128.json",
        v2_dir / "resolution128_ablation.json",
    )
