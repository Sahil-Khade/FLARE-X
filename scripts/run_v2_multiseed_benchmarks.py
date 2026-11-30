"""Multi-seed benchmark v2 runner for AntiFLearning.

Runs:
1. Standard Multi-Seed Benchmark across seeds 42-51 (n=10) for Clean, Attacked, Defended:
   - Uses shared runner (run_fl_experiment)
   - Computes Mean, Sample Std (ddof=1), Min, Max
   - Logs full confusion matrices and weights SHA-256
   - Saves to experiments/v2/multiseed_v2.json
2. Varying Dirichlet Partition Benchmark across seeds 42-46:
   - Partition seed matches the run seed (partition_seed = seed)
   - Verifies and logs whether the class floor (>=200 samples, >=18% each class) was met
   - Saves to experiments/v2/multiseed_v2_partition.json
"""

import json
import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from backend.app.fl.runner import run_fl_experiment


def compute_sample_stats(values):
    """Computes mean, sample std (ddof=1), min, and max."""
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


def run_benchmark_v2(seeds, rounds=10):
    scenarios = ["clean", "attacked", "defended"]
    all_runs = {sc: [] for sc in scenarios}

    print("==========================================================================")
    print(f" AntiFLearning Multi-Seed Benchmark v2 (Seeds: {seeds}, Rounds: {rounds})")
    print("==========================================================================\n")

    for sc in scenarios:
        print(f"--- Running Scenario: {sc.upper()} ---", flush=True)
        for s in seeds:
            res = run_fl_experiment(
                seed=s,
                scenario=sc,
                rounds=rounds,
                partition_seed=445,
            )
            all_runs[sc].append(res)
            print(
                f"  Seed {s:2d} -> Acc: {res['accuracy']:5.2f}% | "
                f"Sens: {res['sensitivity']:5.2f}% | "
                f"Spec: {res['specificity']:5.2f}% | "
                f"F1: {res['f1']:.4f} | "
                f"Loss: {res['loss']:.4f} | "
                f"Final Hash: {res['final_weights_hash'][:12]}...",
                flush=True,
            )

    # Compute summary statistics
    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {sc: {} for sc in scenarios}
    for sc in scenarios:
        for m in metrics_list:
            vals = [r[m] for r in all_runs[sc]]
            summary_stats[sc][m] = compute_sample_stats(vals)

    out_file = BASE_DIR / "experiments" / "v2" / "multiseed_v2.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "seeds": seeds,
            "rounds": rounds,
            "summary": summary_stats,
            "runs": all_runs,
        }, f, indent=2)

    print(f"\nSaved multiseed v2 benchmark to: {out_file}\n")
    return summary_stats, all_runs


def run_partition_variant(seeds, rounds=10):
    scenarios = ["clean", "attacked", "defended"]
    all_runs = {sc: [] for sc in scenarios}
    partition_compliance = {}

    print("==========================================================================")
    print(f" AntiFLearning Partition-Varying Benchmark (Seeds: {seeds})")
    print("==========================================================================\n")

    for sc in scenarios:
        print(f"--- Running Partition-Varying: {sc.upper()} ---", flush=True)
        for s in seeds:
            res = run_fl_experiment(
                seed=s,
                scenario=sc,
                rounds=rounds,
                partition_seed=s,  # Partition seed varies with run seed
            )
            all_runs[sc].append(res)

            # Check compliance with class floor (>=200 imgs, >=18% each class)
            p_stats = res["partition_stats"]
            all_met = True
            client_details = {}
            for cid, stat in p_stats.items():
                total = stat["total"]
                norm_ratio = stat["normal"] / total
                pneu_ratio = stat["pneumonia"] / total
                floor_met = (total >= 200) and (norm_ratio >= 0.18) and (pneu_ratio >= 0.18)
                if not floor_met:
                    all_met = False
                client_details[cid] = {
                    "total": total,
                    "normal_ratio": round(norm_ratio, 4),
                    "pneumonia_ratio": round(pneu_ratio, 4),
                    "floor_met": floor_met,
                }

            partition_compliance[f"seed_{s}"] = {
                "all_clients_met_floor": all_met,
                "clients": client_details,
            }

            print(
                f"  Seed {s:2d} (PartSeed {s:2d}) -> Acc: {res['accuracy']:5.2f}% | "
                f"Sens: {res['sensitivity']:5.2f}% | "
                f"Spec: {res['specificity']:5.2f}% | "
                f"F1: {res['f1']:.4f} | "
                f"Floor Met: {all_met}",
                flush=True,
            )

    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {sc: {} for sc in scenarios}
    for sc in scenarios:
        for m in metrics_list:
            vals = [r[m] for r in all_runs[sc]]
            summary_stats[sc][m] = compute_sample_stats(vals)

    out_file = BASE_DIR / "experiments" / "v2" / "multiseed_v2_partition.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "seeds": seeds,
            "rounds": rounds,
            "partition_compliance": partition_compliance,
            "summary": summary_stats,
            "runs": all_runs,
        }, f, indent=2)

    print(f"\nSaved partition-varying benchmark to: {out_file}\n")
    return summary_stats


def main():
    # Seeds 42-51 (n=10)
    seeds_10 = list(range(42, 52))
    run_benchmark_v2(seeds_10, rounds=10)

    # Partition seed varying with run seed (seeds 42-46)
    seeds_5 = list(range(42, 47))
    run_partition_variant(seeds_5, rounds=10)


if __name__ == "__main__":
    main()

