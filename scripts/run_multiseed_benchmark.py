"""Multi-Seed Evaluation Benchmark for AntiFLearning.

Runs 10 rounds across multiple seeds (e.g. 42, 43, 44, 45, 46) for Clean, Attacked,
and Defended scenarios, producing Mean ± Std metrics for the IEEE research paper.

This script is purely evaluative:
- It does NOT mutate or overwrite experiments/results/ (committed seed-42 benchmark).
- It produces exact Mean ± Std summary tables for Accuracy, Sensitivity, Specificity, Precision, and F1.
- Saves results to experiments/multiseed_benchmark.json.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from backend.app import config
from backend.app.data.loader import get_test_loader
from backend.app.data.partition import partition_data
from backend.app.detection.detector import PoisonDetector
from backend.app.fl.client import HospitalClient
from backend.app.fl.server import FLServer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("multiseed")


def run_single_seed(
    seed: int,
    scenario: str,
    rounds: int = 10,
    attack_type: str = "label_flip",
    malicious_ids: List[int] = None,
) -> Dict:
    if malicious_ids is None:
        malicious_ids = [3, 7] if scenario != "clean" else []

    detection_enabled = scenario == "defended"

    torch.manual_seed(seed)
    np.random.seed(seed)

    server = FLServer(resolution=28)
    detector = PoisonDetector(
        mad_threshold=config.MAD_THRESHOLD,
        persistence_k=config.PERSISTENCE_K,
        persistence_m=config.PERSISTENCE_M,
        warmup_rounds=config.WARMUP_ROUNDS,
    )

    client_loaders, _ = partition_data(
        num_clients=8,
        batch_size=32,
        seed=config.PARTITION_SEED,
        size=28,
    )
    clients = [HospitalClient(cid, client_loaders[cid]) for cid in range(8)]
    test_loader = get_test_loader(batch_size=32, size=28)

    for r in range(1, rounds + 1):
        global_w = server.get_global_weights()
        client_updates = {}
        client_samples = {}

        for client in clients:
            cid = client.client_id
            is_mal = cid in malicious_ids
            delta, num_samples, _ = client.train(
                global_weights=global_w,
                epochs=1,
                lr=0.001,
                is_malicious=is_mal,
                attack_type=attack_type,
            )
            client_updates[cid] = delta
            client_samples[cid] = num_samples

        verdicts, trusted_ids = detector.evaluate_round(
            r, client_updates, detection_enabled=detection_enabled
        )

        trusted_tuples = [(client_updates[cid], client_samples[cid]) for cid in trusted_ids]
        if len(trusted_ids) >= 3 or not detection_enabled:
            server.aggregate(trusted_tuples)

    final_metrics = server.evaluate(test_loader)
    return {
        "seed": seed,
        "scenario": scenario,
        "accuracy": round(float(final_metrics["accuracy"]) * 100, 2),
        "sensitivity": round(float(final_metrics["recall"]) * 100, 2),
        "specificity": round(float(final_metrics["specificity"]) * 100, 2),
        "precision": round(float(final_metrics["precision"]) * 100, 2),
        "f1": round(float(final_metrics["f1"]), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-seed evaluation runner")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    scenarios = ["clean", "attacked", "defended"]
    all_results = {sc: [] for sc in scenarios}

    print("======================================================================")
    print(f" AntiFLearning Multi-Seed Benchmark (Seeds: {args.seeds}, Rounds: {args.rounds})")
    print("======================================================================\n")

    for sc in scenarios:
        print(f"\n--- Running Scenario: {sc.upper()} ---", flush=True)
        for s in args.seeds:
            res = run_single_seed(seed=s, scenario=sc, rounds=args.rounds)
            all_results[sc].append(res)
            print(
                f"  Seed {s:2d} -> Acc: {res['accuracy']:5.2f}% | "
                f"Sens: {res['sensitivity']:5.2f}% | "
                f"Spec: {res['specificity']:5.2f}% | "
                f"F1: {res['f1']:.4f}",
                flush=True,
            )

    # Calculate summary statistics (Mean ± Std)
    summary_table = {}
    for sc in scenarios:
        records = all_results[sc]
        summary_table[sc] = {
            "accuracy_mean": round(float(np.mean([r["accuracy"] for r in records])), 2),
            "accuracy_std": round(float(np.std([r["accuracy"] for r in records])), 2),
            "sensitivity_mean": round(float(np.mean([r["sensitivity"] for r in records])), 2),
            "sensitivity_std": round(float(np.std([r["sensitivity"] for r in records])), 2),
            "specificity_mean": round(float(np.mean([r["specificity"] for r in records])), 2),
            "specificity_std": round(float(np.std([r["specificity"] for r in records])), 2),
            "precision_mean": round(float(np.mean([r["precision"] for r in records])), 2),
            "precision_std": round(float(np.std([r["precision"] for r in records])), 2),
            "f1_mean": round(float(np.mean([r["f1"] for r in records])), 4),
            "f1_std": round(float(np.std([r["f1"] for r in records])), 4),
        }

    # Save to JSON
    out_dir = BASE_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "multiseed_benchmark.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": args.seeds,
                "rounds": args.rounds,
                "per_seed_results": all_results,
                "summary": summary_table,
            },
            f,
            indent=2,
        )

    print("\n======================================================================")
    print(f" FINAL MULTI-SEED RESULTS (Mean ± Std over {len(args.seeds)} seeds: {args.seeds})")
    print("======================================================================")
    print(
        f"{'Metric':<18} | {'Clean Baseline':<18} | {'Attacked (No Defense)':<22} | {'Defended (AntiFLearning)':<22}"
    )
    print("-" * 88)

    for metric in ["accuracy", "sensitivity", "specificity", "precision"]:
        clean_str = f"{summary_table['clean'][metric+'_mean']:.2f} ± {summary_table['clean'][metric+'_std']:.2f}%"
        atk_str = f"{summary_table['attacked'][metric+'_mean']:.2f} ± {summary_table['attacked'][metric+'_std']:.2f}%"
        def_str = f"{summary_table['defended'][metric+'_mean']:.2f} ± {summary_table['defended'][metric+'_std']:.2f}%"
        print(f"{metric.capitalize() + ' (%)':<18} | {clean_str:<18} | {atk_str:<22} | {def_str:<22}")

    f1_clean = f"{summary_table['clean']['f1_mean']:.4f} ± {summary_table['clean']['f1_std']:.4f}"
    f1_atk = f"{summary_table['attacked']['f1_mean']:.4f} ± {summary_table['attacked']['f1_std']:.4f}"
    f1_def = f"{summary_table['defended']['f1_mean']:.4f} ± {summary_table['defended']['f1_std']:.4f}"
    print(f"{'F1-Score':<18} | {f1_clean:<18} | {f1_atk:<22} | {f1_def:<22}")
    print("=" * 88)
    print(f"\nSaved raw multi-seed data to: {out_file}")


if __name__ == "__main__":
    main()
