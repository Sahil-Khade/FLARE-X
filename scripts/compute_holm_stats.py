"""Applies Holm-Bonferroni correction across all Wilcoxon signed-rank tests
reported in Section 9 (baselines at 2 and 3 attackers) and Section 10 (stateless gate ablation).
Saves complete audit records to experiments/v2/stats_holm.json.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent


def holm_adjust(p_values: List[float]) -> List[float]:
    """Applies the step-down Holm-Bonferroni correction to a list of p-values.
    
    Formula:
    Let p_(1) <= p_(2) <= ... <= p_(m) be sorted p-values.
    p_adj_(k) = min(1.0, max_{j <= k} (m - j + 1) * p_(j))
    Ensures monotonicity: p_adj_(1) <= p_adj_(2) <= ... <= p_adj_(m).
    """
    m = len(p_values)
    # Pair each p-value with its original index
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    
    adjusted_indexed = []
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        multiplier = m - rank
        adj = min(1.0, multiplier * p_val)
        running_max = max(running_max, adj)
        adjusted_indexed.append((orig_idx, running_max))
        
    # Re-sort to original order
    adjusted_orig = [None] * m
    for orig_idx, adj_p in adjusted_indexed:
        adjusted_orig[orig_idx] = round(adj_p, 6)
    return adjusted_orig


def main():
    v2_dir = ROOT_DIR / "experiments" / "v2"
    baselines_2att_path = v2_dir / "baselines.json"
    baselines_3att_path = v2_dir / "baselines_3attackers.json"
    ablation_path = v2_dir / "ablation_stateless.json"

    with open(baselines_2att_path, "r", encoding="utf-8") as f:
        b2 = json.load(f)
    with open(baselines_3att_path, "r", encoding="utf-8") as f:
        b3 = json.load(f)
    with open(ablation_path, "r", encoding="utf-8") as f:
        abl = json.load(f)

    # 1. Collect all tests from Section 9.1 (2 attackers)
    tests_9_1 = []
    # FedAvg
    diff_fed = b2["paired_differences_vs_antiflearning"]["antiflearning_minus_fedavg"]
    tests_9_1.append({"section": "9.1", "name": "FedAvg (2 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_fed["accuracy_wilcoxon"]["p_value"]})
    tests_9_1.append({"section": "9.1", "name": "FedAvg (2 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_fed["sensitivity_wilcoxon"]["p_value"]})

    # Median
    diff_med = b2["paired_differences_vs_antiflearning"]["antiflearning_minus_median"]
    tests_9_1.append({"section": "9.1", "name": "Coordinate Median (2 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_med["accuracy_wilcoxon"]["p_value"]})
    tests_9_1.append({"section": "9.1", "name": "Coordinate Median (2 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_med["sensitivity_wilcoxon"]["p_value"]})

    # Trimmed Mean
    diff_tm = b2["paired_differences_vs_antiflearning"]["antiflearning_minus_trimmed_mean"]
    tests_9_1.append({"section": "9.1", "name": "Trimmed Mean trim=2 (2 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_tm["accuracy_wilcoxon"]["p_value"]})
    tests_9_1.append({"section": "9.1", "name": "Trimmed Mean trim=2 (2 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_tm["sensitivity_wilcoxon"]["p_value"]})

    # Krum f=2
    diff_krum = b2["paired_differences_vs_antiflearning"]["antiflearning_minus_krum"]
    tests_9_1.append({"section": "9.1", "name": "Krum f=2 (2 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_krum["accuracy_wilcoxon"]["p_value"]})
    tests_9_1.append({"section": "9.1", "name": "Krum f=2 (2 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_krum["sensitivity_wilcoxon"]["p_value"]})

    # 2. Collect all tests from Section 9.2 (3 attackers)
    tests_9_2 = []
    # FedAvg
    diff_fed3 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_fedavg"]
    tests_9_2.append({"section": "9.2", "name": "FedAvg (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_fed3["accuracy_wilcoxon"]["p_value"]})
    tests_9_2.append({"section": "9.2", "name": "FedAvg (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_fed3["sensitivity_wilcoxon"]["p_value"]})

    # Median
    diff_med3 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_median"]
    tests_9_2.append({"section": "9.2", "name": "Coordinate Median (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_med3["accuracy_wilcoxon"]["p_value"]})
    tests_9_2.append({"section": "9.2", "name": "Coordinate Median (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_med3["sensitivity_wilcoxon"]["p_value"]})

    # Trimmed Mean trim=2 (misspecified)
    diff_tm3_2 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_trimmed_mean"]
    tests_9_2.append({"section": "9.2", "name": "Trimmed Mean trim=2 [misspecified] (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_tm3_2["accuracy_wilcoxon"]["p_value"]})
    tests_9_2.append({"section": "9.2", "name": "Trimmed Mean trim=2 [misspecified] (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_tm3_2["sensitivity_wilcoxon"]["p_value"]})

    # Trimmed Mean trim=3 (if available)
    if "antiflearning_minus_trimmed_mean_trim3" in b3["paired_differences_vs_antiflearning"]:
        diff_tm3_3 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_trimmed_mean_trim3"]
        tests_9_2.append({"section": "9.2", "name": "Trimmed Mean trim=3 (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_tm3_3["accuracy_wilcoxon"]["p_value"]})
        tests_9_2.append({"section": "9.2", "name": "Trimmed Mean trim=3 (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_tm3_3["sensitivity_wilcoxon"]["p_value"]})

    # Krum f=2
    diff_k2 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_krum_f2"]
    tests_9_2.append({"section": "9.2", "name": "Krum f=2 (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_k2["accuracy_wilcoxon"]["p_value"]})
    tests_9_2.append({"section": "9.2", "name": "Krum f=2 (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_k2["sensitivity_wilcoxon"]["p_value"]})

    # Krum f=3
    diff_k3 = b3["paired_differences_vs_antiflearning"]["antiflearning_minus_krum_f3"]
    tests_9_2.append({"section": "9.2", "name": "Krum f=3 (3 att) Accuracy", "metric": "accuracy", "uncorrected_p": diff_k3["accuracy_wilcoxon"]["p_value"]})
    tests_9_2.append({"section": "9.2", "name": "Krum f=3 (3 att) Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_k3["sensitivity_wilcoxon"]["p_value"]})

    # 3. Collect tests from Section 10 (stateless ablation)
    tests_10 = []
    diff_abl = abl["paired_differences_full_minus_stateless"]
    tests_10.append({"section": "10", "name": "Ablation Full vs Stateless Accuracy", "metric": "accuracy", "uncorrected_p": diff_abl["accuracy_wilcoxon"]["p_value"]})
    tests_10.append({"section": "10", "name": "Ablation Full vs Stateless Sensitivity", "metric": "sensitivity", "uncorrected_p": diff_abl["sensitivity_wilcoxon"]["p_value"]})

    all_tests = tests_9_1 + tests_9_2 + tests_10

    # A. Global Holm correction across ALL Wilcoxon tests reported in sections 9 and 10
    all_p = [t["uncorrected_p"] for t in all_tests]
    adj_all_p = holm_adjust(all_p)
    for t, adj in zip(all_tests, adj_all_p):
        t["holm_adjusted_p_global"] = adj
        t["significant_global_alpha_0_05"] = (adj < 0.05)

    # B. Per-table Holm correction (family = table)
    # Table 9.1
    p_9_1 = [t["uncorrected_p"] for t in tests_9_1]
    adj_9_1 = holm_adjust(p_9_1)
    for t, adj in zip(tests_9_1, adj_9_1):
        t["holm_adjusted_p_per_table"] = adj
        t["significant_per_table_alpha_0_05"] = (adj < 0.05)

    # Table 9.2
    p_9_2 = [t["uncorrected_p"] for t in tests_9_2]
    adj_9_2 = holm_adjust(p_9_2)
    for t, adj in zip(tests_9_2, adj_9_2):
        t["holm_adjusted_p_per_table"] = adj
        t["significant_per_table_alpha_0_05"] = (adj < 0.05)

    # Table 10
    p_10 = [t["uncorrected_p"] for t in tests_10]
    adj_10 = holm_adjust(p_10)
    for t, adj in zip(tests_10, adj_10):
        t["holm_adjusted_p_per_table"] = adj
        t["significant_per_table_alpha_0_05"] = (adj < 0.05)

    # C. Per-metric Holm correction (family = accuracy tests, family = sensitivity tests)
    acc_tests = [t for t in all_tests if t["metric"] == "accuracy"]
    adj_acc = holm_adjust([t["uncorrected_p"] for t in acc_tests])
    for t, adj in zip(acc_tests, adj_acc):
        t["holm_adjusted_p_per_metric"] = adj
        t["significant_per_metric_alpha_0_05"] = (adj < 0.05)

    sens_tests = [t for t in all_tests if t["metric"] == "sensitivity"]
    adj_sens = holm_adjust([t["uncorrected_p"] for t in sens_tests])
    for t, adj in zip(sens_tests, adj_sens):
        t["holm_adjusted_p_per_metric"] = adj
        t["significant_per_metric_alpha_0_05"] = (adj < 0.05)

    output = {
        "description": "Holm-Bonferroni adjusted p-values for all Wilcoxon signed-rank tests in Section 9 and Section 10",
        "total_tests": len(all_tests),
        "tests": all_tests,
    }

    out_file = v2_dir / "stats_holm.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved Holm statistics to {out_file}")

    print("\n--- Summary of Holm Corrections ---")
    for t in all_tests:
        print(f"[{t['section']}] {t['name']:55} | uncorrected p={t['uncorrected_p']:8.6f} | Holm global={t['holm_adjusted_p_global']:8.6f} ({'SIG' if t['significant_global_alpha_0_05'] else 'NS'}) | Holm table={t['holm_adjusted_p_per_table']:8.6f} ({'SIG' if t['significant_per_table_alpha_0_05'] else 'NS'})")


if __name__ == "__main__":
    main()
