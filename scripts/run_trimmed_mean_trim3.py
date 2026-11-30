"""Runs Trimmed Mean with trim=3 for 3 attackers across seeds 42-51 (n=10)
and integrates the results into experiments/v2/baselines_3attackers.json.
"""

import functools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import scipy.stats as stats

# Unbuffered print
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


def compute_wilcoxon(diffs: List[float]) -> Dict[str, Any]:
    diffs_arr = np.array(diffs, dtype=np.float64)
    non_zero = diffs_arr[diffs_arr != 0]
    if len(non_zero) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "note": "All paired differences are zero"}
    try:
        res = stats.wilcoxon(diffs_arr)
        return {
            "statistic": round(float(res.statistic), 4),
            "p_value": round(float(res.pvalue), 6),
        }
    except Exception as e:
        return {"statistic": None, "p_value": None, "error": str(e)}


def main():
    json_path = ROOT_DIR / "experiments" / "v2" / "baselines_3attackers.json"
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seeds = data["seeds"]
    malicious_ids = data["malicious_ids"]
    print(f"Running Trimmed Mean (trim=3) for 3 attackers across seeds {seeds}...")

    trim3_runs = []
    for s in seeds:
        t0 = time.time()
        res = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="trimmed_mean",
            trim_count=3,
            rounds=10,
        )
        elapsed = time.time() - t0
        trim3_runs.append(res)
        print(f"Seed {s}: Acc={res['accuracy']:5.2f}% | Sens={res['sensitivity']:5.2f}% | Spec={res['specificity']:5.2f}% ({elapsed:.1f}s)")

    # Summary
    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    trim3_summary = {}
    for m in metrics_list:
        trim3_summary[m] = compute_sample_stats([r[m] for r in trim3_runs])

    # Paired differences vs AntiFLearning
    afl_runs = data["raw_runs"]["antiflearning"]
    acc_diffs = [round(afl["accuracy"] - tm["accuracy"], 2) for afl, tm in zip(afl_runs, trim3_runs)]
    sens_diffs = [round(afl["sensitivity"] - tm["sensitivity"], 2) for afl, tm in zip(afl_runs, trim3_runs)]

    paired_entry = {
        "accuracy_differences": acc_diffs,
        "accuracy_mean_diff": round(float(np.mean(acc_diffs)), 2),
        "accuracy_std_diff": round(float(np.std(acc_diffs, ddof=1)), 2),
        "accuracy_wilcoxon": compute_wilcoxon(acc_diffs),
        "sensitivity_differences": sens_diffs,
        "sensitivity_mean_diff": round(float(np.mean(sens_diffs)), 2),
        "sensitivity_std_diff": round(float(np.std(sens_diffs, ddof=1)), 2),
        "sensitivity_wilcoxon": compute_wilcoxon(sens_diffs),
    }

    print("\n--- Summary for Trimmed Mean (trim=3) ---")
    print(f"Accuracy:    {trim3_summary['accuracy']['mean']}% +/- {trim3_summary['accuracy']['sample_std']}%")
    print(f"Sensitivity: {trim3_summary['sensitivity']['mean']}% +/- {trim3_summary['sensitivity']['sample_std']}%")
    print(f"Specificity: {trim3_summary['specificity']['mean']}% +/- {trim3_summary['specificity']['sample_std']}%")
    print(f"Paired Acc Diff (AFL - TM3):  {paired_entry['accuracy_mean_diff']}% +/- {paired_entry['accuracy_std_diff']}%, Wilcoxon: {paired_entry['accuracy_wilcoxon']}")
    print(f"Paired Sens Diff (AFL - TM3): {paired_entry['sensitivity_mean_diff']}% +/- {paired_entry['sensitivity_std_diff']}%, Wilcoxon: {paired_entry['sensitivity_wilcoxon']}")

    # Insert into data
    data["summary"]["trimmed_mean_trim3"] = trim3_summary
    data["paired_differences_vs_antiflearning"]["antiflearning_minus_trimmed_mean_trim3"] = paired_entry
    data["raw_runs"]["trimmed_mean_trim3"] = trim3_runs

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nUpdated {json_path} successfully.")


if __name__ == "__main__":
    main()
