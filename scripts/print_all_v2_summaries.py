import json
from pathlib import Path

v2_dir = Path("experiments/v2")

files = [
    "baselines.json",
    "baselines_3attackers.json",
    "ablation_stateless.json",
    "attacker_sweep.json",
    "multiseed_v2_partition.json",
]

for fname in files:
    fpath = v2_dir / fname
    if not fpath.exists():
        print(f"MISSING: {fname}")
        continue
    with open(fpath, "r") as f:
        data = json.load(f)
    print("\n" + "=" * 80)
    print(f"FILE: {fname}")
    print("=" * 80)
    if "summary" in data:
        print("SUMMARY:")
        for k, v in data["summary"].items():
            if isinstance(v, dict) and "accuracy" in v:
                acc = v["accuracy"]
                sens = v.get("sensitivity", {})
                spec = v.get("specificity", {})
                print(f"  {k:25s} | Acc: {acc['mean']:5.2f}% +/- {acc['sample_std']:4.2f}% | Sens: {sens.get('mean', 0):5.2f}% +/- {sens.get('sample_std', 0):4.2f}% | Spec: {spec.get('mean', 0):5.2f}% +/- {spec.get('sample_std', 0):4.2f}%")
            else:
                print(f"  {k}: {v}")
    if "paired_differences_vs_antiflearning" in data:
        print("\nPAIRED DIFFERENCES VS ANTIFLEARNING:")
        for k, v in data["paired_differences_vs_antiflearning"].items():
            print(f"  {k}: Acc diff mean={v['accuracy_mean_diff']}, std={v['accuracy_std_diff']}, Wilcoxon={v['accuracy_wilcoxon']}")
            print(f"     Sens diff mean={v['sensitivity_mean_diff']}, std={v['sensitivity_std_diff']}, Wilcoxon={v['sensitivity_wilcoxon']}")
    if "paired_differences_full_minus_stateless" in data:
        print("\nPAIRED DIFFERENCES FULL MINUS STATELESS:")
        v = data["paired_differences_full_minus_stateless"]
        print(f"  Acc diff mean={v['accuracy_mean_diff']}, std={v['accuracy_std_diff']}, Wilcoxon={v['accuracy_wilcoxon']}")
        print(f"  Sens diff mean={v['sensitivity_mean_diff']}, std={v['sensitivity_std_diff']}, Wilcoxon={v['sensitivity_wilcoxon']}")
        print(f"  Admitted R3-10: Full={v['total_attacker_updates_admitted_r3_10_full']}, Stateless={v['total_attacker_updates_admitted_r3_10_stateless']}")
    if "partition_compliance_summary" in data:
        print(f"PARTITION COMPLIANCE: {data['partition_compliance_summary']}")
