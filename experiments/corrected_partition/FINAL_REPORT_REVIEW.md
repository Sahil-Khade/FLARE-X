# FLARE-X — Final Methodological & Reporting Review

**Date:** December 9, 2026  
**Reviewed Document:** [`experiments/corrected_partition/FINAL_10_SEED_BENCHMARK_REPORT.md`](FINAL_10_SEED_BENCHMARK_REPORT.md)  
**Source Data Audited:** [`experiments/corrected_partition/multiseed_partition_enforced.json`](multiseed_partition_enforced.json) (preserved untouched)

---

## 1. Corrections Applied

1. **Test-Set Pooling Clarification (`6,240` vs. `624` Images)**
   - **Original phrasing:** `"Aggregated Test Confusion Matrices (10 × 624 = 6,240 Total Test Evaluations per Scenario)"` (`Pooled Matrix (6,240 evaluations)`).
   - **Correction:** Explicitly stated in Section 5 and Section 9 that all `6,240` prediction evaluations come from the **same `624` held-out test images (`234` Normal, `390` Pneumonia)** evaluated once per seed across the `10` seed-specific models (`10 × 624`), **not** `6,240` unique images.

2. **Poison-Detection Accounting Audit (`164 / 200` Malicious Slots in `Defended`)**
   - **Finding from raw JSON (`per_round_logs`) and `detector.py` quarantine state rules:**
     - `multiseed_partition_enforced.json` records `admitted_clients` and `excluded_clients` per round, without storing per-round cosine scores after a client enters permanent quarantine.
     - Reconstructing the `PoisonDetector` state machine (`Rejected` on strike 1, `Excluded` lock on strike 2 within `M=3` rounds or `trust < 50`, and `already_excluded = True` thereafter) cleanly partitions all `200` malicious client-round submissions (`10 seeds × 2 attackers × 10 rounds`) into three mutually exclusive counts:
       - **Actively rejected by the detector prior to/at quarantine lock:** **`40 / 200` (`20.00%`)** across `R1–R10` (`40 / 76 = 52.63%` of unquarantined malicious submissions; `17 / 160 = 10.62%` in `R3–R10`).
       - **Excluded due to prior permanent quarantine (`already_excluded`):** **`124 / 200` (`62.00%`)** across `R1–R10` (`124 / 160 = 77.50%` in `R3–R10`).
       - **Admitted into `FedAvg` aggregation (`FN`):** **`36 / 200` (`18.00%`)** across `R1–R10` (`36 / 76 = 47.37%` of unquarantined submissions; `19 / 160 = 11.88%` in `R3–R10`).
     - **Terminology correction:** `40 + 124 = 164 / 200` (`82.00%`) is accurately labeled the **system-level malicious update blocking rate** (combining active detector rejections and persistent-quarantine exclusions), **not** a standalone per-round detector rejection rate. Honest submissions (`600` slots) remain `1 / 600` (`0.17%`) active single-round FP, `0 / 600` (`0.00%`) prior-quarantine exclusions, and `599 / 600` (`99.83%`) admitted.

3. **Holm–Bonferroni Multiple-Comparison Adjustment**
   - Preserved all original exact two-sided Wilcoxon signed-rank `p`-values in Section 7 and added step-down **Holm–Bonferroni adjusted `p`-values** across both the `m = 10` reported table tests (`p_Holm (m=10)`) and the complete `m = 21` metric-pair matrix (`3` pairs × `7` metrics, `p_Holm (m=21)`).
   - **Impact on conclusions (`alpha = 0.05`):**
     - **Retained significance:** `Clean − Attacked` and `Defended − Attacked` gains in **Pneumonia-class sensitivity** and **F1-score** (`unadjusted p = 0.001953` → `p_Holm = 0.019531` [`m=10`], `0.041016` [`m=21`]).
     - **No longer significant after adjustment:** `Clean − Attacked` Accuracy (`p = 0.013672 → p_Holm = 0.070312`), `Defended − Attacked` Accuracy (`p = 0.011719 → p_Holm = 0.070312`), and the slight `Defended − Clean` Accuracy difference (`-0.30 pp`, `p = 0.031250 → p_Holm = 0.125000`). Thus `Defended` shows **zero** statistically significant differences from `Clean` after multiple-testing control.

4. **Causal Language Refinement**
   - Updated Sections 3 and 8 to state explicitly that `seed` and `partition_seed` vary together (`partition_seed = seed`), so per-seed variation reflects co-varying data splits, initial weights, and SGD batch order—framing the attacker sample-share pattern as an empirical association rather than attributing variance solely to partitioning.

5. **Pneumonia-Class Sensitivity Framing**
   - Replaced `"clinical recall"` / ambiguous sensitivity wording across Sections 5, 7, 8, and 9 with **Pneumonia-class sensitivity** (retrospective benchmark recall on `PneumoniaMNIST`, not evidence of clinical effectiveness).

---

## 2. Preservation & Verification Checks

Executed after editing `FINAL_10_SEED_BENCHMARK_REPORT.md` and writing `FINAL_REPORT_REVIEW.md`:
- `multiseed_partition_enforced.json` timestamp/contents untouched (`198,207` bytes; no benchmark rerun or model modification).
- `git diff experiments/v2/` empty (all V2 artifacts preserved untouched).
- `python scripts/check_report_vs_json.py` exited `0`.
- Model weights (`models/final_model_64.pth`, `models/final_model_128.pth`), training code, defense logic, and frontend remain unchanged.
