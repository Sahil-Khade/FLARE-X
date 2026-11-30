"""Comprehensive v2 Extensions Runner:

Executes:
1. baselines_3attackers.json:
   - FedAvg, Coordinate-wise Median, Trimmed Mean (trim 2), Krum (f=2), Krum (f=3), AntiFLearning.
   - 3 attackers (CIDs [3, 6, 7]), Seeds 42-51 (n=10), 10 communication rounds.
   - Paired per-seed differences (AntiFLearning minus each baseline) for accuracy and sensitivity.
   - Wilcoxon signed-rank test p-values and statistics.
   - honest_clients_wrongly_excluded tracking.

2. baselines.json (re-run at n=10, seeds 42-51):
   - FedAvg (attacked), Coordinate-wise Median, Trimmed Mean (trim 2), Krum (f=2), AntiFLearning.
   - 2 attackers (CIDs [3, 7]), Seeds 42-51 (n=10), 10 communication rounds.
   - Paired per-seed differences (AntiFLearning minus each baseline) for accuracy and sensitivity.
   - Wilcoxon signed-rank test p-values and statistics.
   - honest_clients_wrongly_excluded tracking.

3. ablation_stateless.json (re-run at n=10, seeds 42-51):
   - Full AntiFLearning vs Stateless Gate.
   - 2 attackers (CIDs [3, 7]), Seeds 42-51 (n=10), 10 communication rounds.
   - Paired per-seed differences (Full minus Stateless) for accuracy and sensitivity with Wilcoxon p-value.
   - Attacker updates admitted in rounds 3-10.
   - honest_clients_wrongly_excluded tracking.

4. attacker_sweep.json (re-run at n=10, seeds 42-51):
   - 1, 2, 3, and 4 attackers out of 8 clients.
   - Seeds 42-51 (n=10), 10 communication rounds, Defended scenario.
   - honest_clients_wrongly_excluded per run and summary.

5. multiseed_v2_partition.json (re-run at n=10, seeds 42-51):
   - All 3 scenarios: Clean, Attacked, Defended.
   - Partition seed varies with run seed (partition_seed = seed).
   - Verifies class floor compliance (>=200 imgs, >=18% each class).
   - honest_clients_wrongly_excluded per run.
"""

import functools
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import scipy.stats as stats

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


def run_baselines_3attackers(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" 1. Baselines at 3 Attackers (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
    print("=" * 75)

    malicious_ids = [3, 6, 7]
    methods = ["fedavg", "median", "trimmed_mean", "krum_f2", "krum_f3", "antiflearning"]
    runs_by_method = {m: [] for m in methods}

    for s in seeds:
        print(f"\n--- Seed {s} (3 Attackers) ---")
        # 1. FedAvg (attacked)
        res_fed = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="fedavg",
            rounds=10,
        )
        runs_by_method["fedavg"].append(res_fed)
        print(f"  FedAvg         -> Acc: {res_fed['accuracy']:5.2f}% | Sens: {res_fed['sensitivity']:5.2f}%")

        # 2. Median
        res_med = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="median",
            rounds=10,
        )
        runs_by_method["median"].append(res_med)
        print(f"  Median         -> Acc: {res_med['accuracy']:5.2f}% | Sens: {res_med['sensitivity']:5.2f}%")

        # 3. Trimmed Mean (trim 2)
        res_trm = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="trimmed_mean",
            rounds=10,
        )
        runs_by_method["trimmed_mean"].append(res_trm)
        print(f"  Trimmed Mean   -> Acc: {res_trm['accuracy']:5.2f}% | Sens: {res_trm['sensitivity']:5.2f}%")

        # 4. Krum f=2
        res_kf2 = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="krum",
            krum_f=2,
            rounds=10,
        )
        runs_by_method["krum_f2"].append(res_kf2)
        print(f"  Krum (f=2)     -> Acc: {res_kf2['accuracy']:5.2f}% | Sens: {res_kf2['sensitivity']:5.2f}%")

        # 5. Krum f=3
        res_kf3 = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="krum",
            krum_f=3,
            rounds=10,
        )
        runs_by_method["krum_f3"].append(res_kf3)
        print(f"  Krum (f=3)     -> Acc: {res_kf3['accuracy']:5.2f}% | Sens: {res_kf3['sensitivity']:5.2f}%")

        # 6. AntiFLearning Defended
        res_afl = run_fl_experiment(
            seed=s,
            scenario="defended",
            malicious_ids=malicious_ids,
            rounds=10,
        )
        runs_by_method["antiflearning"].append(res_afl)
        print(f"  AntiFLearning  -> Acc: {res_afl['accuracy']:5.2f}% | Sens: {res_afl['sensitivity']:5.2f}% | Excl Honest: {res_afl['honest_clients_wrongly_excluded']}")

    # Compute summary stats
    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {m: {} for m in methods}
    for m in methods:
        for metric in metrics_list:
            summary_stats[m][metric] = compute_sample_stats([r[metric] for r in runs_by_method[m]])

    # Compute paired differences: AntiFLearning minus each baseline
    baseline_names = ["fedavg", "median", "trimmed_mean", "krum_f2", "krum_f3"]
    paired_differences = {}
    afl_runs = runs_by_method["antiflearning"]

    for b_name in baseline_names:
        b_runs = runs_by_method[b_name]
        acc_diffs = [round(a["accuracy"] - b["accuracy"], 2) for a, b in zip(afl_runs, b_runs)]
        sens_diffs = [round(a["sensitivity"] - b["sensitivity"], 2) for a, b in zip(afl_runs, b_runs)]
        
        per_seed_diffs = []
        for a, b in zip(afl_runs, b_runs):
            per_seed_diffs.append({
                "seed": a["seed"],
                "antiflearning_acc": a["accuracy"],
                "baseline_acc": b["accuracy"],
                "acc_diff": round(a["accuracy"] - b["accuracy"], 2),
                "antiflearning_sens": a["sensitivity"],
                "baseline_sens": b["sensitivity"],
                "sens_diff": round(a["sensitivity"] - b["sensitivity"], 2),
            })

        paired_differences[f"antiflearning_minus_{b_name}"] = {
            "accuracy_differences": acc_diffs,
            "accuracy_mean_diff": round(float(np.mean(acc_diffs)), 2),
            "accuracy_std_diff": round(float(np.std(acc_diffs, ddof=1)), 2),
            "accuracy_wilcoxon": compute_wilcoxon(acc_diffs),
            "sensitivity_differences": sens_diffs,
            "sensitivity_mean_diff": round(float(np.mean(sens_diffs)), 2),
            "sensitivity_std_diff": round(float(np.std(sens_diffs, ddof=1)), 2),
            "sensitivity_wilcoxon": compute_wilcoxon(sens_diffs),
            "per_seed_details": per_seed_diffs,
        }

    output_data = {
        "description": "Byzantine robust baselines and AntiFLearning under 3 malicious clients (37.5%) across seeds 42-51 (n=10)",
        "seeds": seeds,
        "rounds": 10,
        "malicious_ids": malicious_ids,
        "summary": summary_stats,
        "paired_differences_vs_antiflearning": paired_differences,
        "raw_runs": runs_by_method,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved baselines_3attackers to: {output_path}")
    return output_data


def run_baselines_10seeds(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" 2. Re-running Baselines at 2 Attackers (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
    print("=" * 75)

    malicious_ids = [3, 7]
    methods = ["fedavg", "median", "trimmed_mean", "krum", "antiflearning"]
    runs_by_method = {m: [] for m in methods}

    for s in seeds:
        print(f"\n--- Seed {s} (2 Attackers) ---")
        # 1. FedAvg (attacked)
        res_fed = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="fedavg",
            rounds=10,
        )
        runs_by_method["fedavg"].append(res_fed)
        print(f"  FedAvg         -> Acc: {res_fed['accuracy']:5.2f}% | Sens: {res_fed['sensitivity']:5.2f}%")

        # 2. Median
        res_med = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="median",
            rounds=10,
        )
        runs_by_method["median"].append(res_med)
        print(f"  Median         -> Acc: {res_med['accuracy']:5.2f}% | Sens: {res_med['sensitivity']:5.2f}%")

        # 3. Trimmed Mean (trim 2)
        res_trm = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="trimmed_mean",
            rounds=10,
        )
        runs_by_method["trimmed_mean"].append(res_trm)
        print(f"  Trimmed Mean   -> Acc: {res_trm['accuracy']:5.2f}% | Sens: {res_trm['sensitivity']:5.2f}%")

        # 4. Krum (f=2)
        res_kru = run_fl_experiment(
            seed=s,
            scenario="attacked",
            malicious_ids=malicious_ids,
            aggregation_method="krum",
            krum_f=2,
            rounds=10,
        )
        runs_by_method["krum"].append(res_kru)
        print(f"  Krum (f=2)     -> Acc: {res_kru['accuracy']:5.2f}% | Sens: {res_kru['sensitivity']:5.2f}%")

        # 5. AntiFLearning (defended)
        res_afl = run_fl_experiment(
            seed=s,
            scenario="defended",
            malicious_ids=malicious_ids,
            rounds=10,
        )
        runs_by_method["antiflearning"].append(res_afl)
        print(f"  AntiFLearning  -> Acc: {res_afl['accuracy']:5.2f}% | Sens: {res_afl['sensitivity']:5.2f}% | Excl Honest: {res_afl['honest_clients_wrongly_excluded']}")

    # Compute summary stats
    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {m: {} for m in methods}
    for m in methods:
        for metric in metrics_list:
            summary_stats[m][metric] = compute_sample_stats([r[metric] for r in runs_by_method[m]])

    # Compute paired differences: AntiFLearning minus each baseline
    baseline_names = ["fedavg", "median", "trimmed_mean", "krum"]
    paired_differences = {}
    afl_runs = runs_by_method["antiflearning"]

    for b_name in baseline_names:
        b_runs = runs_by_method[b_name]
        acc_diffs = [round(a["accuracy"] - b["accuracy"], 2) for a, b in zip(afl_runs, b_runs)]
        sens_diffs = [round(a["sensitivity"] - b["sensitivity"], 2) for a, b in zip(afl_runs, b_runs)]

        per_seed_diffs = []
        for a, b in zip(afl_runs, b_runs):
            per_seed_diffs.append({
                "seed": a["seed"],
                "antiflearning_acc": a["accuracy"],
                "baseline_acc": b["accuracy"],
                "acc_diff": round(a["accuracy"] - b["accuracy"], 2),
                "antiflearning_sens": a["sensitivity"],
                "baseline_sens": b["sensitivity"],
                "sens_diff": round(a["sensitivity"] - b["sensitivity"], 2),
            })

        paired_differences[f"antiflearning_minus_{b_name}"] = {
            "accuracy_differences": acc_diffs,
            "accuracy_mean_diff": round(float(np.mean(acc_diffs)), 2),
            "accuracy_std_diff": round(float(np.std(acc_diffs, ddof=1)), 2),
            "accuracy_wilcoxon": compute_wilcoxon(acc_diffs),
            "sensitivity_differences": sens_diffs,
            "sensitivity_mean_diff": round(float(np.mean(sens_diffs)), 2),
            "sensitivity_std_diff": round(float(np.std(sens_diffs, ddof=1)), 2),
            "sensitivity_wilcoxon": compute_wilcoxon(sens_diffs),
            "per_seed_details": per_seed_diffs,
        }

    output_data = {
        "description": "Byzantine robust baselines and AntiFLearning under 2 malicious clients (25%) across seeds 42-51 (n=10)",
        "seeds": seeds,
        "rounds": 10,
        "malicious_ids": malicious_ids,
        "summary": summary_stats,
        "paired_differences_vs_antiflearning": paired_differences,
        "raw_runs": runs_by_method,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved baselines (n=10) to: {output_path}")
    return output_data


def run_ablation_stateless_10seeds(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" 3. Re-running Stateless Gate Ablation (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
    print("=" * 75)

    malicious_ids = {3, 7}
    full_runs = []
    stateless_runs = []

    for s in seeds:
        print(f"\n--- Seed {s}: Full vs Stateless ---")
        res_full = run_fl_experiment(
            seed=s,
            scenario="defended",
            stateless_gate=False,
            rounds=10,
        )
        full_runs.append(res_full)

        res_stateless = run_fl_experiment(
            seed=s,
            scenario="defended",
            stateless_gate=True,
            rounds=10,
        )
        stateless_runs.append(res_stateless)

        print(f"  Full      -> Acc: {res_full['accuracy']:5.2f}% | Sens: {res_full['sensitivity']:5.2f}% | Excl Honest: {res_full['honest_clients_wrongly_excluded']}")
        print(f"  Stateless -> Acc: {res_stateless['accuracy']:5.2f}% | Sens: {res_stateless['sensitivity']:5.2f}% | Excl Honest: {res_stateless['honest_clients_wrongly_excluded']}")

    # Per-seed analysis and admitted updates in rounds 3-10
    analysis_per_seed = []
    acc_diffs = []
    sens_diffs = []

    for full, st in zip(full_runs, stateless_runs):
        s = full["seed"]
        full_admitted_r3_10 = 0
        stateless_admitted_r3_10 = 0
        for r_log in full["per_round_logs"]:
            if r_log["round"] >= 3:
                admitted = set(r_log["admitted_clients"])
                full_admitted_r3_10 += len(admitted.intersection(malicious_ids))
        for r_log in st["per_round_logs"]:
            if r_log["round"] >= 3:
                admitted = set(r_log["admitted_clients"])
                stateless_admitted_r3_10 += len(admitted.intersection(malicious_ids))

        a_diff = round(full["accuracy"] - st["accuracy"], 2)
        s_diff = round(full["sensitivity"] - st["sensitivity"], 2)
        acc_diffs.append(a_diff)
        sens_diffs.append(s_diff)

        analysis_per_seed.append({
            "seed": s,
            "full_acc": full["accuracy"],
            "stateless_acc": st["accuracy"],
            "acc_diff_full_minus_stateless": a_diff,
            "full_sens": full["sensitivity"],
            "stateless_sens": st["sensitivity"],
            "sens_diff_full_minus_stateless": s_diff,
            "full_attacker_updates_admitted_r3_10": full_admitted_r3_10,
            "stateless_attacker_updates_admitted_r3_10": stateless_admitted_r3_10,
            "full_honest_wrongly_excluded": full["honest_clients_wrongly_excluded"],
            "stateless_honest_wrongly_excluded": st["honest_clients_wrongly_excluded"],
        })

    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {
        "full_antiflearning": {},
        "stateless_gate": {},
    }
    for metric in metrics_list:
        summary_stats["full_antiflearning"][metric] = compute_sample_stats([r[metric] for r in full_runs])
        summary_stats["stateless_gate"][metric] = compute_sample_stats([r[metric] for r in stateless_runs])

    paired_summary = {
        "accuracy_differences": acc_diffs,
        "accuracy_mean_diff": round(float(np.mean(acc_diffs)), 2),
        "accuracy_std_diff": round(float(np.std(acc_diffs, ddof=1)), 2),
        "accuracy_wilcoxon": compute_wilcoxon(acc_diffs),
        "sensitivity_differences": sens_diffs,
        "sensitivity_mean_diff": round(float(np.mean(sens_diffs)), 2),
        "sensitivity_std_diff": round(float(np.std(sens_diffs, ddof=1)), 2),
        "sensitivity_wilcoxon": compute_wilcoxon(sens_diffs),
        "total_attacker_updates_admitted_r3_10_full": sum(x["full_attacker_updates_admitted_r3_10"] for x in analysis_per_seed),
        "total_attacker_updates_admitted_r3_10_stateless": sum(x["stateless_attacker_updates_admitted_r3_10"] for x in analysis_per_seed),
    }

    output_data = {
        "description": "Stateless gate ablation: Full AntiFLearning (persistent quarantine) vs Stateless Gate (per-round threshold only) across seeds 42-51 (n=10)",
        "seeds": seeds,
        "rounds": 10,
        "summary": summary_stats,
        "paired_differences_full_minus_stateless": paired_summary,
        "comparison_per_seed": analysis_per_seed,
        "raw_full_runs": full_runs,
        "raw_stateless_runs": stateless_runs,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved ablation_stateless (n=10) to: {output_path}")
    return output_data


def run_attacker_sweep_10seeds(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" 4. Attacker Sweep (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
    print("=" * 75)

    sweep_configs = [
        {"name": "1_attacker_12.5pct", "count": 1, "malicious_ids": [3]},
        {"name": "2_attackers_25.0pct", "count": 2, "malicious_ids": [3, 7]},
        {"name": "3_attackers_37.5pct", "count": 3, "malicious_ids": [3, 6, 7]},
        {"name": "4_attackers_50.0pct", "count": 4, "malicious_ids": [2, 3, 6, 7]},
    ]

    results_by_ratio = {}
    for cfg in sweep_configs:
        c_name = cfg["name"]
        m_ids = cfg["malicious_ids"]
        print(f"\n--- Testing Attacker Ratio: {c_name} (Malicious CIDs: {m_ids}) ---")
        ratio_runs = []
        for s in seeds:
            res = run_fl_experiment(
                seed=s,
                scenario="defended",
                malicious_ids=m_ids,
                rounds=10,
            )
            ratio_runs.append(res)
            print(f"  Seed {s} -> Acc: {res['accuracy']:5.2f}% | Sens: {res['sensitivity']:5.2f}% | Excl Honest: {res['honest_clients_wrongly_excluded']}")
        results_by_ratio[c_name] = ratio_runs

    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary = {}
    for c_name, runs in results_by_ratio.items():
        summary[c_name] = {}
        for metric in metrics_list:
            summary[c_name][metric] = compute_sample_stats([r[metric] for r in runs])
        wrongly_excluded_all = [r["honest_clients_wrongly_excluded_count"] for r in runs]
        summary[c_name]["honest_clients_wrongly_excluded_count"] = {
            "total": sum(wrongly_excluded_all),
            "mean": round(float(np.mean(wrongly_excluded_all)), 2),
            "per_seed": wrongly_excluded_all,
        }

    output_data = {
        "description": "Attacker-ratio sweep: defended performance with 1, 2, 3, 4 malicious clients out of 8 across seeds 42-51 (n=10)",
        "seeds": seeds,
        "rounds": 10,
        "summary": summary,
        "raw_runs": results_by_ratio,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved attacker sweep (n=10) to: {output_path}")
    return output_data


def run_multiseed_v2_partition_10seeds(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f" 5. Partition-Varying Benchmark (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
    print("=" * 75)

    scenarios = ["clean", "attacked", "defended"]
    all_runs = {sc: [] for sc in scenarios}
    partition_compliance = {}

    for s in seeds:
        print(f"\n--- Partition Seed {s} (All 3 Scenarios) ---")
        for sc in scenarios:
            res = run_fl_experiment(
                seed=s,
                scenario=sc,
                rounds=10,
                partition_seed=s,  # Partition seed varies with run seed
            )
            all_runs[sc].append(res)

            # Check compliance with floor on first scenario (clean)
            if sc == "clean":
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
                    client_details[str(cid)] = {
                        "total": total,
                        "normal_ratio": round(norm_ratio, 4),
                        "pneumonia_ratio": round(pneu_ratio, 4),
                        "floor_met": floor_met,
                    }

                partition_compliance[f"seed_{s}"] = {
                    "all_clients_met_floor": all_met,
                    "clients": client_details,
                }

            print(f"  {sc.upper():8s} -> Acc: {res['accuracy']:5.2f}% | Sens: {res['sensitivity']:5.2f}% | Excl Honest: {res['honest_clients_wrongly_excluded']}")

    metrics_list = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]
    summary_stats = {sc: {} for sc in scenarios}
    for sc in scenarios:
        for metric in metrics_list:
            summary_stats[sc][metric] = compute_sample_stats([r[metric] for r in all_runs[sc]])
        wrongly_excluded_all = [r["honest_clients_wrongly_excluded_count"] for r in all_runs[sc]]
        summary_stats[sc]["honest_clients_wrongly_excluded_count"] = {
            "total": sum(wrongly_excluded_all),
            "mean": round(float(np.mean(wrongly_excluded_all)), 2),
            "per_seed": wrongly_excluded_all,
        }

    output_data = {
        "description": "Partition-varying Dirichlet benchmark (partition_seed = seed) across clean, attacked, and defended scenarios for seeds 42-51 (n=10)",
        "seeds": seeds,
        "rounds": 10,
        "partition_compliance": partition_compliance,
        "summary": summary_stats,
        "runs": all_runs,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved partition-varying benchmark (n=10) to: {output_path}")
    return output_data


def main():
    seeds_10 = list(range(42, 52))
    v2_dir = ROOT_DIR / "experiments" / "v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # 1. baselines_3attackers.json
    run_baselines_3attackers(seeds_10, v2_dir / "baselines_3attackers.json")

    # 2. baselines.json
    run_baselines_10seeds(seeds_10, v2_dir / "baselines.json")

    # 3. ablation_stateless.json
    run_ablation_stateless_10seeds(seeds_10, v2_dir / "ablation_stateless.json")

    # 4. attacker_sweep.json
    run_attacker_sweep_10seeds(seeds_10, v2_dir / "attacker_sweep.json")

    # 5. multiseed_v2_partition.json
    run_multiseed_v2_partition_10seeds(seeds_10, v2_dir / "multiseed_v2_partition.json")

    print("\n" + "=" * 75)
    print(" ALL 5 BENCHMARK EXTENSIONS COMPLETED SUCCESSFULLY AT n=10!")
    print("=" * 75)


if __name__ == "__main__":
    main()
