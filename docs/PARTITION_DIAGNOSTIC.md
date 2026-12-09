# FLARE-X Partition Compliance Diagnostic Report (Phase 3)

**Scope:** Investigation of the 7/10 partition-compliance floor failures reported in `experiments/v2/multiseed_v2_partition.json` (`seeds 42–51`).

---

## 1. Compliance Rules Checked

`backend/app/data/partition.py` (`partition_data`) partitions the official **PneumoniaMNIST** training split (`4,708` images: `1,214` Normal [25.79%], `3,494` Pneumonia [74.21%]) across `8` simulated hospitals (`H1`–`H8`) using two independent `Dirichlet(alpha = 2.0)` draws per class (`class 0` and `class 1`), subject to:
1. **Minimum sample count**: `total >= 200` per client (`config.MIN_CLIENT_SAMPLES = 200`)
2. **Minimum class ratio floor**: `normal_ratio >= 0.18` and `pneumonia_ratio >= 0.18` per client (`config.MIN_CLASS_RATIO = 0.18`)

---

## 2. Root Cause Analysis

1. **Zero missing or duplicated samples**: Across all tested seeds (`445` and `42–51`), `len(all_indices) == len(set(all_indices)) == 4,708`. There is no sample loss, leakage, or duplication defect.
2. **Rejection-sampling budget exhaustion (`max_attempts = 100`)**: Because PneumoniaMNIST only has `25.79%` Normal images and `dirichlet_0` / `dirichlet_1` are sampled independently, the empirical probability that a single `Dirichlet(2.0)` draw satisfies both `total >= 200` and `min(r0, r1) >= 0.18` across all 8 clients simultaneously is **~0.27%** (`0.18%–0.39%` over 10,000 draws).
3. **Expected pass rate within 100 attempts**: $1 - (1 - 0.0027)^{100} \approx 23.7\%$, closely matching the observed **3 of 10** passing seeds (`42, 50, 51`). When all 100 attempts fail, the legacy loop breaks and returns the 100th non-compliant draw silently.

---

## 3. Seed-by-Seed Diagnostic Table

| Seed | Unique & Complete (4,708) | Min Client Samples | Min Normal Ratio | Min Pneumonia Ratio | Legacy (`max_attempts=100`) | First Compliant Attempt (of 10,000) | Empirical Pass Rate | Failing Hospitals (Legacy) |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **445** *(default)* | Yes | 294 | **0.1324** | 0.3231 | **FAIL** | — | — | `H1 (r0=0.132)`, `H3 (r0=0.155)` |
| **42** | Yes | 252 | 0.1836 | 0.6283 | **PASS** | 12 | 0.27% | — |
| **43** | Yes | 380 | **0.1237** | 0.5092 | **FAIL** | 154 | 0.26% | `H2 (0.154)`, `H3 (0.177)`, `H5 (0.124)`, `H6 (0.131)` |
| **44** | Yes | **181** | **0.0117** | 0.5493 | **FAIL** | 239 | 0.24% | `H3 (0.043)`, `H6 (n=181)`, `H7 (0.012)`, `H8 (0.179)` |
| **45** | Yes | 247 | **0.0896** | 0.4981 | **FAIL** | 800 | 0.33% | `H1 (0.094)`, `H4 (0.177)`, `H5 (0.127)`, `H7 (0.090)` |
| **46** | Yes | 258 | **0.0913** | 0.4551 | **FAIL** | 662 | 0.39% | `H1 (0.091)`, `H5 (0.116)` |
| **47** | Yes | 310 | **0.0591** | 0.3351 | **FAIL** | 507 | 0.28% | `H2 (0.118)`, `H6 (0.059)`, `H8 (0.071)` |
| **48** | Yes | **171** | **0.0334** | **0.1754** | **FAIL** | 1,710 | 0.18% | `H3 (n=171)`, `H4 (0.033)`, `H5 (r1=0.175)`, `H6 (0.167)`, `H7 (0.163)` |
| **49** | Yes | 238 | **0.0289** | 0.4454 | **FAIL** | 112 | 0.25% | `H1 (0.173)`, `H4 (0.060)`, `H8 (0.029)` |
| **50** | Yes | 261 | 0.1850 | 0.4881 | **PASS** | 65 | 0.34% | — |
| **51** | Yes | 299 | 0.2121 | 0.6471 | **PASS** | 21 | 0.27% | — |

---

## 4. Preserved Legacy Mode vs. Corrected Protocol

- **Preserved default (`enforce_floor=False, max_attempts=100`)**: Left intact so `experiments/v2/` artifacts remain 100% reproducible (now logs a warning when the 100-attempt cap expires without meeting the floor).
- **Corrected opt-in protocol (`enforce_floor=True`)**: Expands the rejection-sampling budget (default `5,000` attempts) and verifies all constraints (`10/10` seeds `42–51` pass when tested via `python scripts/run_partition_corrected.py --check-only`).
