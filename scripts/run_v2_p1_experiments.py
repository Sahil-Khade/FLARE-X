"""Script to execute P1 empirical experiments for AntiFLearning:
1. Stateless-gate ablation (Task 5):
   Defended scenario, seeds 42-46, comparing full AntiFLearning vs stateless gate.
   Records per-round admissions, attacker updates admitted in rounds 3-10, acc/sens diff.
   Saves to experiments/v2/ablation_stateless.json.

2. Diagnostic for late-round score drift (Task 6):
   Seed 42 defended vs screening-off (attacked).
   Logs per round: L2 norm, blended/head/full cosine to median, cosine to honest mean.
   Generates publication-quality plot to experiments/v2/drift_diagnostics.png.
   Saves to experiments/v2/drift_diagnostics.json.

3. Byzantine baselines (Task 7):
   Seeds 42-46, 10 rounds, 25% label-flip attack.
   Methods: FedAvg (attacked), Coordinate-wise Median, Trimmed Mean (trim 2), Krum (f=2).
   Saves to experiments/v2/baselines.json.

4. Attacker-ratio sweep (Task 8):
   Seeds 42-46, 10 rounds, Defended scenario.
   Malicious client ratios: 1/8 (12.5%), 2/8 (25%), 3/8 (37.5%), 4/8 (50%).
   Saves to experiments/v2/attacker_sweep.json.
"""

import functools
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

# Force unbuffered output
print = functools.partial(print, flush=True)

# Ensure backend and repo root are in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from app.fl.runner import run_fl_experiment


def compute_sample_stats(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": round(float(np.mean(arr)), 2),
        "std": round(std_val, 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def run_stateless_ablation(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(" Running Task 5: Stateless-Gate Ablation (Seeds 42-46)")
    print("=" * 70)

    # We run (a) Full AntiFLearning (persistent quarantine) and (b) Stateless gate (per-round threshold only)
    full_runs = []
    stateless_runs = []

    for s in seeds:
        print(f"--- Seed {s}: Full AntiFLearning ---")
        res_full = run_fl_experiment(
            seed=s,
            scenario="defended",
            stateless_gate=False,
            rounds=10,
        )
        full_runs.append(res_full)
        print(f"  Full -> Acc: {res_full['accuracy']}% | Sens: {res_full['sensitivity']}% | Spec: {res_full['specificity']}%")

        print(f"--- Seed {s}: Stateless Gate ---")
        res_stateless = run_fl_experiment(
            seed=s,
            scenario="defended",
            stateless_gate=True,
            rounds=10,
        )
        stateless_runs.append(res_stateless)
        print(f"  Stateless -> Acc: {res_stateless['accuracy']}% | Sens: {res_stateless['sensitivity']}% | Spec: {res_stateless['specificity']}%")

    # Analyze attacker updates admitted in rounds 3-10
    malicious_ids = {3, 7}
    analysis_per_seed = []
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

        acc_diff = round(full["accuracy"] - st["accuracy"], 2)
        sens_diff = round(full["sensitivity"] - st["sensitivity"], 2)

        analysis_per_seed.append({
            "seed": s,
            "full_acc": full["accuracy"],
            "stateless_acc": st["accuracy"],
            "acc_diff_full_minus_stateless": acc_diff,
            "full_sens": full["sensitivity"],
            "stateless_sens": st["sensitivity"],
            "sens_diff_full_minus_stateless": sens_diff,
            "full_attacker_updates_admitted_r3_10": full_admitted_r3_10,
            "stateless_attacker_updates_admitted_r3_10": stateless_admitted_r3_10,
        })

    summary = {
        "full_antiflearning": {
            "accuracy": compute_sample_stats([r["accuracy"] for r in full_runs]),
            "sensitivity": compute_sample_stats([r["sensitivity"] for r in full_runs]),
            "specificity": compute_sample_stats([r["specificity"] for r in full_runs]),
            "f1": compute_sample_stats([r["f1"] for r in full_runs]),
        },
        "stateless_gate": {
            "accuracy": compute_sample_stats([r["accuracy"] for r in stateless_runs]),
            "sensitivity": compute_sample_stats([r["sensitivity"] for r in stateless_runs]),
            "specificity": compute_sample_stats([r["specificity"] for r in stateless_runs]),
            "f1": compute_sample_stats([r["f1"] for r in stateless_runs]),
        },
        "comparison_per_seed": analysis_per_seed,
        "raw_full_runs": full_runs,
        "raw_stateless_runs": stateless_runs,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved stateless ablation to: {output_path}")
    return summary


def run_drift_diagnostics(output_json: Path, output_plot: Path):
    print("\n" + "=" * 70)
    print(" Running Task 6: Score Drift Diagnostics (Seed 42)")
    print("=" * 70)

    # 1. Defended run
    print("--- Running Seed 42 Defended with Diagnostics ---")
    defended_res = run_fl_experiment(
        seed=42,
        scenario="defended",
        rounds=10,
        record_diagnostics=True,
    )

    # 2. Screening-off (Attacked) run
    print("--- Running Seed 42 Screening-Off (Attacked) with Diagnostics ---")
    attacked_res = run_fl_experiment(
        seed=42,
        scenario="attacked",
        rounds=10,
        record_diagnostics=True,
    )

    diagnostics_data = {
        "seed": 42,
        "defended": {
            "final_accuracy": defended_res["accuracy"],
            "final_sensitivity": defended_res["sensitivity"],
            "final_specificity": defended_res["specificity"],
            "final_f1": defended_res["f1"],
            "diagnostics": defended_res["diagnostics"],
        },
        "screening_off": {
            "final_accuracy": attacked_res["accuracy"],
            "final_sensitivity": attacked_res["sensitivity"],
            "final_specificity": attacked_res["specificity"],
            "final_f1": attacked_res["f1"],
            "diagnostics": attacked_res["diagnostics"],
        },
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(diagnostics_data, f, indent=2)
    print(f"Saved drift diagnostics JSON to: {output_json}")

    # Generate plot using matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rounds = [d["round"] for d in defended_res["diagnostics"]]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        fig.suptitle("AntiFLearning Drift Diagnostics (Seed 42: Defended vs Screening-Off)", fontsize=14, fontweight="bold")

        # Function to extract series
        def extract_series(diag_list):
            r_list = []
            honest_blended_means = []
            honest_blended_stds = []
            honest_l2_means = []
            honest_l2_stds = []
            att_3_blended = []
            att_7_blended = []
            att_3_l2 = []
            att_7_l2 = []

            for r_entry in diag_list:
                r_num = r_entry["round"]
                r_list.append(r_num)
                c_dict = r_entry["clients"]
                honest_b = [c_dict[cid]["blended_cos_to_median"] for cid in c_dict if not c_dict[cid]["is_attacker"]]
                honest_l = [c_dict[cid]["l2_norm"] for cid in c_dict if not c_dict[cid]["is_attacker"]]

                honest_blended_means.append(np.mean(honest_b))
                honest_blended_stds.append(np.std(honest_b))
                honest_l2_means.append(np.mean(honest_l))
                honest_l2_stds.append(np.std(honest_l))

                att_3_blended.append(c_dict[3]["blended_cos_to_median"])
                att_7_blended.append(c_dict[7]["blended_cos_to_median"])
                att_3_l2.append(c_dict[3]["l2_norm"])
                att_7_l2.append(c_dict[7]["l2_norm"])

            return {
                "rounds": r_list,
                "honest_b_mean": np.array(honest_blended_means),
                "honest_b_std": np.array(honest_blended_stds),
                "honest_l_mean": np.array(honest_l2_means),
                "honest_l_std": np.array(honest_l2_stds),
                "att_3_b": np.array(att_3_blended),
                "att_7_b": np.array(att_7_blended),
                "att_3_l": np.array(att_3_l2),
                "att_7_l": np.array(att_7_l2),
            }

        s_def = extract_series(defended_res["diagnostics"])
        s_off = extract_series(attacked_res["diagnostics"])

        # Plot 1: Defended - Blended Cosine
        ax = axes[0, 0]
        ax.plot(s_def["rounds"], s_def["honest_b_mean"], label="Honest Mean", color="#1f77b4", lw=2)
        ax.fill_between(s_def["rounds"], s_def["honest_b_mean"] - s_def["honest_b_std"], s_def["honest_b_mean"] + s_def["honest_b_std"], alpha=0.25, color="#1f77b4", label="Honest ±1 Std")
        ax.plot(s_def["rounds"], s_def["att_3_b"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
        ax.plot(s_def["rounds"], s_def["att_7_b"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
        ax.axhline(0.0, color="gray", linestyle="-.", alpha=0.7, label="Rejection Threshold (0.0)")
        ax.set_title("Defended: Blended Cosine to Median vs Round", fontsize=11, fontweight="semibold")
        ax.set_ylabel("Blended Cosine")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

        # Plot 2: Screening-Off - Blended Cosine
        ax = axes[0, 1]
        ax.plot(s_off["rounds"], s_off["honest_b_mean"], label="Honest Mean", color="#1f77b4", lw=2)
        ax.fill_between(s_off["rounds"], s_off["honest_b_mean"] - s_off["honest_b_std"], s_off["honest_b_mean"] + s_off["honest_b_std"], alpha=0.25, color="#1f77b4", label="Honest ±1 Std")
        ax.plot(s_off["rounds"], s_off["att_3_b"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
        ax.plot(s_off["rounds"], s_off["att_7_b"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
        ax.axhline(0.0, color="gray", linestyle="-.", alpha=0.7)
        ax.set_title("Screening-Off: Blended Cosine to Median vs Round", fontsize=11, fontweight="semibold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

        # Plot 3: Defended - Update L2 Norm
        ax = axes[1, 0]
        ax.plot(s_def["rounds"], s_def["honest_l_mean"], label="Honest Mean", color="#2ca02c", lw=2)
        ax.fill_between(s_def["rounds"], s_def["honest_l_mean"] - s_def["honest_l_std"], s_def["honest_l_mean"] + s_def["honest_l_std"], alpha=0.25, color="#2ca02c", label="Honest ±1 Std")
        ax.plot(s_def["rounds"], s_def["att_3_l"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
        ax.plot(s_def["rounds"], s_def["att_7_l"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
        ax.set_title("Defended: Update L2 Norm vs Round", fontsize=11, fontweight="semibold")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("L2 Norm ||Delta_w||")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

        # Plot 4: Screening-Off - Update L2 Norm
        ax = axes[1, 1]
        ax.plot(s_off["rounds"], s_off["honest_l_mean"], label="Honest Mean", color="#2ca02c", lw=2)
        ax.fill_between(s_off["rounds"], s_off["honest_l_mean"] - s_off["honest_l_std"], s_off["honest_l_mean"] + s_off["honest_l_std"], alpha=0.25, color="#2ca02c", label="Honest ±1 Std")
        ax.plot(s_off["rounds"], s_off["att_3_l"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
        ax.plot(s_off["rounds"], s_off["att_7_l"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
        ax.set_title("Screening-Off: Update L2 Norm vs Round", fontsize=11, fontweight="semibold")
        ax.set_xlabel("Communication Round")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

        plt.tight_layout()
        plt.savefig(output_plot, dpi=300)
        plt.close()
        print(f"Saved drift diagnostics plot to: {output_plot}")
    except Exception as e:
        print(f"Warning: Failed to render matplotlib plot: {e}")


def run_baselines(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(" Running Task 7: Byzantine Robust Baselines (Seeds 42-46)")
    print("=" * 70)

    # Load FedAvg (attacked) from multiseed_v2.json if available
    multiseed_v2_path = output_path.parent / "multiseed_v2.json"
    fedavg_runs = []
    if multiseed_v2_path.exists():
        with open(multiseed_v2_path, "r", encoding="utf-8") as f:
            mv2 = json.load(f)
            # Filter attacked runs for seeds 42-46
            runs_dict = mv2.get("runs", mv2.get("raw_runs", {}))
            fedavg_runs = [r for r in runs_dict.get("attacked", []) if r["seed"] in seeds]

    if not fedavg_runs:
        print("--- Running FedAvg (Attacked) ---")
        for s in seeds:
            res = run_fl_experiment(seed=s, scenario="attacked", rounds=10)
            fedavg_runs.append(res)

    results_by_method = {
        "fedavg": fedavg_runs,
        "median": [],
        "trimmed_mean": [],
        "krum": [],
    }

    # Run Coordinate-wise Median
    print("--- Running Coordinate-wise Median Baseline ---")
    for s in seeds:
        print(f"  Seed {s} (Median)...")
        res = run_fl_experiment(
            seed=s,
            scenario="attacked",
            aggregation_method="median",
            rounds=10,
        )
        results_by_method["median"].append(res)
        print(f"    Acc: {res['accuracy']}% | Sens: {res['sensitivity']}% | Spec: {res['specificity']}% | F1: {res['f1']}")

    # Run Trimmed Mean (trim 2 each side)
    print("--- Running Trimmed Mean Baseline (trim 2 each side) ---")
    for s in seeds:
        print(f"  Seed {s} (Trimmed Mean)...")
        res = run_fl_experiment(
            seed=s,
            scenario="attacked",
            aggregation_method="trimmed_mean",
            rounds=10,
        )
        results_by_method["trimmed_mean"].append(res)
        print(f"    Acc: {res['accuracy']}% | Sens: {res['sensitivity']}% | Spec: {res['specificity']}% | F1: {res['f1']}")

    # Run Krum (f=2)
    print("--- Running Krum Baseline (f=2) ---")
    for s in seeds:
        print(f"  Seed {s} (Krum)...")
        res = run_fl_experiment(
            seed=s,
            scenario="attacked",
            aggregation_method="krum",
            rounds=10,
        )
        results_by_method["krum"].append(res)
        print(f"    Acc: {res['accuracy']}% | Sens: {res['sensitivity']}% | Spec: {res['specificity']}% | F1: {res['f1']}")

    summary = {
        "summary": {},
        "raw_runs": results_by_method,
    }

    for method, runs in results_by_method.items():
        summary["summary"][method] = {
            "accuracy": compute_sample_stats([r["accuracy"] for r in runs]),
            "sensitivity": compute_sample_stats([r["sensitivity"] for r in runs]),
            "specificity": compute_sample_stats([r["specificity"] for r in runs]),
            "f1": compute_sample_stats([r["f1"] for r in runs]),
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved baselines benchmark to: {output_path}")
    return summary


def run_attacker_sweep(seeds: List[int], output_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(" Running Task 8: Attacker-Ratio Sweep (Defended Scenario, Seeds 42-46)")
    print("=" * 70)

    sweep_configs = [
        {"name": "1_attacker_12.5pct", "count": 1, "malicious_ids": [3]},
        {"name": "2_attackers_25.0pct", "count": 2, "malicious_ids": [3, 7]},
        {"name": "3_attackers_37.5pct", "count": 3, "malicious_ids": [1, 3, 7]},
        {"name": "4_attackers_50.0pct", "count": 4, "malicious_ids": [1, 3, 5, 7]},
    ]

    # Load 2_attackers from multiseed_v2.json if available
    multiseed_v2_path = output_path.parent / "multiseed_v2.json"
    defended_2att_runs = {}
    if multiseed_v2_path.exists():
        with open(multiseed_v2_path, "r", encoding="utf-8") as f:
            mv2 = json.load(f)
            runs_dict = mv2.get("runs", mv2.get("raw_runs", {}))
            for r in runs_dict.get("defended", []):
                if r["seed"] in seeds:
                    defended_2att_runs[r["seed"]] = r

    results_by_ratio = {}
    for cfg in sweep_configs:
        c_name = cfg["name"]
        m_ids = cfg["malicious_ids"]
        print(f"\n--- Testing Attacker Ratio: {c_name} (Malicious CIDs: {m_ids}) ---")
        ratio_runs = []
        for s in seeds:
            if cfg["count"] == 2 and s in defended_2att_runs:
                res = defended_2att_runs[s]
                print(f"  Seed {s} (reusing defended): Acc {res['accuracy']}% | Sens {res['sensitivity']}% | Spec {res['specificity']}%")
            else:
                print(f"  Seed {s} (running {c_name})...")
                res = run_fl_experiment(
                    seed=s,
                    scenario="defended",
                    malicious_ids=m_ids,
                    rounds=10,
                )
                print(f"  Seed {s} -> Acc: {res['accuracy']}% | Sens: {res['sensitivity']}% | Spec: {res['specificity']}% | F1: {res['f1']}")
            ratio_runs.append(res)
        results_by_ratio[c_name] = ratio_runs

    summary = {
        "summary": {},
        "raw_runs": results_by_ratio,
    }

    for c_name, runs in results_by_ratio.items():
        summary["summary"][c_name] = {
            "accuracy": compute_sample_stats([r["accuracy"] for r in runs]),
            "sensitivity": compute_sample_stats([r["sensitivity"] for r in runs]),
            "specificity": compute_sample_stats([r["specificity"] for r in runs]),
            "f1": compute_sample_stats([r["f1"] for r in runs]),
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved attacker sweep to: {output_path}")
    return summary


def main():
    v2_dir = ROOT_DIR / "experiments" / "v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]

    # Task 5: Stateless ablation
    stateless_file = v2_dir / "ablation_stateless.json"
    if not stateless_file.exists():
        run_stateless_ablation(seeds, stateless_file)
    else:
        print(f"Task 5 already completed: {stateless_file}")

    # Task 6: Drift diagnostics
    drift_json = v2_dir / "drift_diagnostics.json"
    drift_png = v2_dir / "drift_diagnostics.png"
    if not (drift_json.exists() and drift_png.exists()):
        run_drift_diagnostics(drift_json, drift_png)
    else:
        print(f"Task 6 already completed: {drift_json}")

    # Task 7: Baselines
    baselines_file = v2_dir / "baselines.json"
    if not baselines_file.exists():
        run_baselines(seeds, baselines_file)
    else:
        print(f"Task 7 already completed: {baselines_file}")

    # Task 8: Attacker sweep
    sweep_file = v2_dir / "attacker_sweep.json"
    if not sweep_file.exists():
        run_attacker_sweep(seeds, sweep_file)
    else:
        print(f"Task 8 already completed: {sweep_file}")

    print("\n" + "=" * 70)
    print(" ALL P1 EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
