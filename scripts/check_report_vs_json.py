"""Recompute and verify all numbers modified/added in the v2 final pass against REPORT.md."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "experiments" / "v2"
REPORT_PATH = V2_DIR / "REPORT.md"

MALICIOUS = {3, 7}


def first_perm_both_round(logs: list[dict]) -> int | None:
    for idx in range(len(logs)):
        if all(MALICIOUS.issubset(set(entry["excluded_clients"])) for entry in logs[idx:]):
            return int(logs[idx]["round"])
    return None


def main() -> int:
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    errors: list[str] = []

    # 1. Verify attack_type metadata in all v2 JSON files
    print("=== 1. JSON Metadata (attack_type) ===")
    for p in sorted(V2_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        atk = data.get("attack_type")
        desc = data.get("description", "")
        print(f"  {p.name}: attack_type={atk!r}")
        if atk != "label_flip":
            errors.append(f"{p.name} missing attack_type='label_flip'")
        if "label_flip" not in desc:
            errors.append(f"{p.name} description lacks 'label_flip'")

    # 2. Item 1: 128 px exclusions & early admissions (resolution128.json)
    print("\n=== 2. 128 px Exclusions & Admissions (resolution128.json) ===")
    r128 = json.loads((V2_DIR / "resolution128.json").read_text(encoding="utf-8"))
    for key in ("defended_new", "defended_old"):
        runs = r128["raw_runs"][key]
        adm_all = 0
        adm_r3_10 = 0
        hon_excl = 0
        print(f"  [{key}]")
        for run in runs:
            logs = run["per_round_logs"]
            a_all = sum(len(set(r["admitted_clients"]) & MALICIOUS) for r in logs)
            a_r3 = sum(len(set(r["admitted_clients"]) & MALICIOUS) for r in logs if r["round"] >= 3)
            h_ex = sum(len(set(r["excluded_clients"]) - MALICIOUS) for r in logs)
            perm_r = first_perm_both_round(logs)
            adm_all += a_all
            adm_r3_10 += a_r3
            hon_excl += h_ex
            print(
                f"    Seed {run['seed']}: perm_both=R{perm_r}, admitted_all={a_all}/20, admitted_r3_10={a_r3}/16, honest_excl={h_ex}"
            )
        print(f"    TOTAL {key}: {adm_all}/100 all rounds ({adm_r3_10}/80 R3-10), honest_excl={hon_excl}")
        expected_all = 18 if key == "defended_new" else 20
        if adm_all != expected_all or adm_r3_10 != 8 or hon_excl != 0:
            errors.append(f"Unexpected 128px {key} counts: {adm_all}/100, {adm_r3_10}/80, hon={hon_excl}")

    clean_mean_128 = r128["summary"]["clean"]["accuracy"]["mean"]
    att_mean_128 = r128["summary"]["attacked"]["accuracy"]["mean"]
    new_mean_128 = r128["summary"]["defended_new_head_slice_401602"]["accuracy"]["mean"]
    old_mean_128 = r128["summary"]["defended_old_head_slice_100546"]["accuracy"]["mean"]
    max_abs_diff = max(
        abs(row["accuracy_difference_new_minus_old"]) for row in r128["head_slice_behavior_comparison"]
    )
    print(
        f"  128 px Means: Clean={clean_mean_128:.2f}%, Attacked={att_mean_128:.2f}%, "
        f"New={new_mean_128:.2f}%, Old={old_mean_128:.2f}%, max_seed_abs_diff={max_abs_diff:.2f} pp"
    )

    # 3. Item 1d: 28 px defended admissions (multiseed_v2.json)
    print("\n=== 3. 28 px Defended Admissions (multiseed_v2.json) ===")
    ms28 = json.loads((V2_DIR / "multiseed_v2.json").read_text(encoding="utf-8"))
    adm28_all = 0
    adm28_r3_10 = 0
    hon28_excl = 0
    for run in ms28["runs"]["defended"]:
        logs = run["per_round_logs"]
        adm28_all += sum(len(set(r["admitted_clients"]) & MALICIOUS) for r in logs)
        adm28_r3_10 += sum(len(set(r["admitted_clients"]) & MALICIOUS) for r in logs if r["round"] >= 3)
        hon28_excl += sum(len(set(r["excluded_clients"]) - MALICIOUS) for r in logs)
    print(f"  28 px defended (10 seeds): {adm28_all}/200 all rounds ({adm28_r3_10}/160 R3-10), honest_excl={hon28_excl}")
    if adm28_all != 6 or adm28_r3_10 != 1 or hon28_excl != 0:
        errors.append(f"Unexpected 28px counts: {adm28_all}/200, {adm28_r3_10}/160, hon={hon28_excl}")

    # 4. Item 4: Table IV values (determinism_check.json)
    print("\n=== 4. Determinism Check Table IV Values (determinism_check.json) ===")
    det = json.loads((V2_DIR / "determinism_check.json").read_text(encoding="utf-8"))
    for sc in ("clean", "attacked", "defended"):
        acc = det["scenarios"][sc]["run1"]["accuracy"]
        h = det["scenarios"][sc]["run1"]["final_weights_hash"]
        print(f"  {sc}: acc={acc:.2f}%, hash={h[:16]}...")

    # 5. W1: Drift diagnostics R3-10 (drift_diagnostics.json)
    print("\n=== 5. Drift Diagnostics R3-10 (drift_diagnostics.json) ===")
    dd = json.loads((V2_DIR / "drift_diagnostics.json").read_text(encoding="utf-8"))
    r3_10 = [r for r in dd["defended"]["diagnostics"] if r["round"] >= 3]
    c3 = [r["clients"]["3"]["blended_cos_to_median"] for r in r3_10]
    c7 = [r["clients"]["7"]["blended_cos_to_median"] for r in r3_10]
    c3_pos = sum(x > 0 for x in c3)
    c7_pos = sum(x > 0 for x in c7)
    r3_10_min = min(c3 + c7)
    r3_10_max = max(c3 + c7)
    print(f"  Client 3 positive in {c3_pos}/8 rounds; range [{min(c3):.4f}, {max(c3):.4f}]")
    print(f"  Client 7 positive in {c7_pos}/8 rounds; range [{min(c7):.4f}, {max(c7):.4f}]")
    print(f"  Combined R3-10 attacker blended_cos range: [{r3_10_min:.4f}, {r3_10_max:.4f}] ({r3_10_min:.2f} to +{r3_10_max:.2f})")
    if c3_pos != 7 or c7_pos != 6:
        errors.append(f"Unexpected W1 positive counts: c3={c3_pos}, c7={c7_pos}")

    # 6. W2: Median vs Trimmed Mean trim=3 equality (baselines_3attackers.json)
    print("\n=== 6. Median vs Trimmed Mean (trim=3) Equivalence (baselines_3attackers.json) ===")
    b3 = json.loads((V2_DIR / "baselines_3attackers.json").read_text(encoding="utf-8"))
    med_s = b3["summary"]["median"]
    tr3_s = b3["summary"]["trimmed_mean_trim3"]
    med_raw = [{k: v for k, v in r.items() if k != "aggregation_method"} for r in b3["raw_runs"]["median"]]
    tr3_raw = [{k: v for k, v in r.items() if k != "aggregation_method"} for r in b3["raw_runs"]["trimmed_mean_trim3"]]
    print(f"  Median summary Acc={med_s['accuracy']['mean']:.2f}%, Sens={med_s['sensitivity']['mean']:.2f}%")
    print(f"  Trim=3 summary Acc={tr3_s['accuracy']['mean']:.2f}%, Sens={tr3_s['sensitivity']['mean']:.2f}%")
    print(f"  Per-seed identical (metrics, hashes, logs): {med_raw == tr3_raw}")
    if med_raw != tr3_raw:
        errors.append("Median and trimmed_mean_trim3 are not identical across seeds")

    # 7. W3: Holm families (stats_holm.json)
    print("\n=== 7. Holm-Bonferroni Families (stats_holm.json) ===")
    sh = json.loads((V2_DIR / "stats_holm.json").read_text(encoding="utf-8"))
    tests = sh["tests"]
    sig_table = [t for t in tests if t["significant_per_table_alpha_0_05"]]
    sig_global = [t for t in tests if t["significant_global_alpha_0_05"]]
    sens_table_only = [
        t for t in sig_table if not t["significant_global_alpha_0_05"] and t["metric"] == "sensitivity"
    ]
    print(f"  Total tests: {len(tests)} | Sig per-table: {len(sig_table)} | Sig global: {len(sig_global)}")
    print("  Sensitivity sig per-table but NOT global:")
    for t in sens_table_only:
        print(
            f"    - Sec {t['section']} {t['name']}: per_table_p={t['holm_adjusted_p_per_table']:.6f}, global_p={t['holm_adjusted_p_global']:.6f}"
        )
    if len(tests) != 22 or len(sig_table) != 13 or len(sig_global) != 9 or len(sens_table_only) != 3:
        errors.append("Holm counts mismatch")

    # 8. Assert expected numbers & absence of banned phrases in REPORT.md
    print("\n=== 8. REPORT.md Verification ===")
    required_substrings = [
        "18 of 100",
        "20 of 100",
        "8 of 80",
        "6 of 200",
        "1 of 160",
        "86.86%",
        "7 of 8",
        "6 of 8",
        "-0.25",
        "+0.36",
        "13 of 22",
        "9 of 22",
        "No stateless-gate ablation was run at 128 px.",
        "higher sensitivity, significant against most baselines",
        "torch.get_num_threads()",
    ]
    for sub in required_substrings:
        if sub not in report_text:
            errors.append(f"Missing required text in REPORT.md: {sub!r}")

    banned_checks = [
        ("100% quarantined", report_text),
        ("resolution128_ablation", report_text),
        ("flips positive", report_text),
        ("from round 3 onward", report_text),
        ("PyTorch 2.x", report_text),
    ]
    for phrase, haystack in banned_checks:
        if phrase in haystack:
            errors.append(f"Banned phrase still present in REPORT.md: {phrase!r}")

    # Check Section 7 specifically for "in all rounds" and "sign-flip"
    sec7_match = re.search(r"## 7\. High-Resolution.*?(?=\n## 8\.)", report_text, re.DOTALL)
    if sec7_match:
        sec7 = sec7_match.group(0)
        if "in all rounds" in sec7:
            errors.append("Banned phrase 'in all rounds' found in Section 7")
        if "sign-flip" in sec7:
            errors.append("Banned phrase 'sign-flip' found in Section 7")

    if errors:
        print("\nFAILED CHECKS:")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    print("  All REPORT.md assertions and banned-string checks PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
