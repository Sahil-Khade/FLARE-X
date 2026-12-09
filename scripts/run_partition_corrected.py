"""Corrected Partition-Compliance Diagnostic & Benchmark Protocol (Phase 3).

Preserves experiments/v2/ completely untouched while providing an explicit
corrected protocol using partition_data(..., enforce_floor=True) so all
10 seeds (42-51) satisfy both min_samples >= 200 and min_class_ratio >= 0.18.

Usage:
  python scripts/run_partition_corrected.py --check-only
  python scripts/run_partition_corrected.py --run-benchmark
  python scripts/run_partition_corrected.py --run-benchmark --seeds 42 --rounds 10
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.data.partition import partition_data
from scripts.run_v2_multiseed_benchmarks import compute_sample_stats

METRICS_LIST = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "loss"]


def summarize_runs(scenario_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes sample statistics across runs matching multiseed_v2_partition.json."""
    summary = {
        m: compute_sample_stats([r[m] for r in scenario_runs])
        for m in METRICS_LIST
    }
    summary["honest_exclusions_total"] = sum(
        int(r.get("honest_clients_wrongly_excluded_count", 0)) for r in scenario_runs
    )
    summary["seeds_with_honest_exclusions"] = [
        r["seed"] for r in scenario_runs if r.get("honest_clients_wrongly_excluded_count", 0) > 0
    ]
    return summary


def check_enforced_partitions(seeds=range(42, 52)) -> Dict[str, Any]:
    """Verifies that all seeds satisfy min_samples >= 200 and min_class_ratio >= 0.18."""
    report = {}
    for seed in seeds:
        _, stats = partition_data(seed=seed, enforce_floor=True)
        all_ok = all(
            s["total"] >= 200
            and (s["normal"] / s["total"]) >= 0.18
            and (s["pneumonia"] / s["total"]) >= 0.18
            for s in stats.values()
        )
        report[f"seed_{seed}"] = {
            "all_clients_met_floor": all_ok,
            "min_total": min(s["total"] for s in stats.values()),
            "min_normal_ratio": round(min(s["normal"] / s["total"] for s in stats.values()), 4),
            "min_pneumonia_ratio": round(min(s["pneumonia"] / s["total"] for s in stats.values()), 4),
            "clients": stats,
        }
        print(
            f"seed={seed}: floor_met={all_ok} | min_n={report[f'seed_{seed}']['min_total']} "
            f"| min_r0={report[f'seed_{seed}']['min_normal_ratio']:.4f} "
            f"| min_r1={report[f'seed_{seed}']['min_pneumonia_ratio']:.4f}"
        )
    return report


def run_corrected_benchmark(
    seeds: List[int],
    rounds: int = 10,
    out_path: Path = BASE_DIR / "experiments" / "corrected_partition" / "multiseed_partition_enforced.json",
) -> Dict[str, Any]:
    """Executes the corrected enforce_floor=True FL benchmark and saves results separately from experiments/v2/."""
    import app.data.partition as part_mod
    orig_partition = part_mod.partition_data

    def _enforced_partition(*p_args, **p_kwargs):
        p_kwargs.setdefault("enforce_floor", True)
        return orig_partition(*p_args, **p_kwargs)

    part_mod.partition_data = _enforced_partition
    import app.fl.runner as runner_mod
    runner_mod.partition_data = _enforced_partition

    try:
        compliance = check_enforced_partitions(seeds)
        runs: Dict[str, List[Dict[str, Any]]] = {"clean": [], "attacked": [], "defended": []}
        t0 = time.time()
        for seed in seeds:
            for sc in ("clean", "attacked", "defended"):
                res = runner_mod.run_fl_experiment(
                    seed=seed,
                    scenario=sc,
                    rounds=rounds,
                    partition_seed=seed,
                )
                runs[sc].append(res)
                print(
                    f"seed={seed} {sc}: acc={res['accuracy']}% "
                    f"sens={res['sensitivity']}% excl={res['honest_clients_wrongly_excluded']}",
                    flush=True,
                )

        payload = {
            "description": "Corrected partition-varying benchmark with enforce_floor=True (isolated from experiments/v2/)",
            "protocol": {
                "enforce_floor": True,
                "alpha": 2.0,
                "min_samples": 200,
                "min_class_ratio": 0.18,
                "seeds": list(seeds),
                "rounds": rounds,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            "partition_compliance": compliance,
            "summary": {sc: summarize_runs(runs[sc]) for sc in runs},
            "runs": runs,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {out_path}")
        return payload
    finally:
        part_mod.partition_data = orig_partition
        runner_mod.partition_data = orig_partition


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corrected partition compliance protocol")
    parser.add_argument("--check-only", action="store_true", help="Verify partition floor compliance only")
    parser.add_argument("--run-benchmark", action="store_true", help="Run FL benchmark under enforce_floor=True")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)), help="Seeds to evaluate")
    parser.add_argument("--rounds", type=int, default=10, help="FL communication rounds per run")
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "experiments" / "corrected_partition" / "multiseed_partition_enforced.json",
        help="Output JSON path (outside experiments/v2/)",
    )
    args = parser.parse_args()

    if args.run_benchmark:
        run_corrected_benchmark(seeds=args.seeds, rounds=args.rounds, out_path=args.output)
    else:
        check_enforced_partitions(seeds=args.seeds)
