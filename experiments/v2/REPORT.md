# AntiFLearning Reproducibility & Empirical Validation Report (v2)

**Repository:** `AntiFLearning` (`D:\AntiFLearning`)  
**Date:** December 1, 2026  
**Execution Environment:** Windows 11 (`Windows-11-10.0.26200-SP0`), Python `3.13.3`, PyTorch `2.14.0+cpu`, NumPy `2.2.5`, CPU Only (`torch.get_num_threads() = 4`) *(original v2 JSON benchmark artifacts generated on Windows 11 AMD64, Python 3.12.10, 10 CPU threads)*  
**Status:** All P0 and P1 experimental requirements empirically verified and defensible.

---

## 1. Master Traceability Matrix: Claims to Raw JSON Artefacts

Every metric, standard deviation, weights hash, parameter count, and p-value reported herein is derived directly from executable runs in `experiments/v2/`. Zero numbers are estimated or hand-edited.

| Claim / Section | Source JSON File | Key Path in JSON | Empirical Value |
|---|---|---|---|
| Seed 42 Clean Accuracy (Table IV) | `experiments/v2/determinism_check.json` | `clean.run1.accuracy` | 87.18% |
| Seed 42 Attacked Accuracy (Table IV) | `experiments/v2/determinism_check.json` | `attacked.run1.accuracy` | 73.08% |
| Seed 42 Defended Accuracy (Table IV) | `experiments/v2/determinism_check.json` | `defended.run1.accuracy` | 86.54% |
| Double-run Weights Hash Match (Defended) | `experiments/v2/determinism_check.json` | `defended.run1.final_weights_hash` == `run2...` | `0fe392c1fc4c6f4b...` (Match: True) |
| Multi-seed Defended Mean Acc ($n=10$) | `experiments/v2/multiseed_v2.json` | `summary.defended.accuracy.mean` | 86.41% |
| Multi-seed Defended Sample Std ($n=10$) | `experiments/v2/multiseed_v2.json` | `summary.defended.accuracy.sample_std` | 1.08% |
| Multi-seed Defended Sensitivity ($n=10$) | `experiments/v2/multiseed_v2.json` | `summary.defended.sensitivity.mean` | 93.80% |
| Multi-seed Defended Specificity ($n=10$) | `experiments/v2/multiseed_v2.json` | `summary.defended.specificity.mean` | 74.10% |
| Plain FedAvg Accuracy ($n=10$) | `experiments/v2/baselines.json` | `summary.fedavg.accuracy.mean` | 73.01% $\pm$ 3.49% |
| Median Baseline Accuracy ($n=10$) | `experiments/v2/baselines.json` | `summary.median.accuracy.mean` | 86.60% $\pm$ 0.46% |
| Trimmed Mean Baseline Accuracy ($n=10$) | `experiments/v2/baselines.json` | `summary.trimmed_mean.accuracy.mean` | 86.49% $\pm$ 0.49% |
| Krum ($f=2$) Baseline Accuracy ($n=10$) | `experiments/v2/baselines.json` | `summary.krum.accuracy.mean` | 86.33% $\pm$ 1.34% |
| AntiFLearning vs Median Acc Wilcoxon p-value | `experiments/v2/baselines.json` | `paired_differences_vs_antiflearning.antiflearning_minus_median.accuracy_wilcoxon.p_value` | 0.853516 (Holm $p_{\text{adj}} = 1.000$, NS) |
| AntiFLearning vs Median Sens Wilcoxon p-value | `experiments/v2/baselines.json` | `paired_differences_vs_antiflearning.antiflearning_minus_median.sensitivity_wilcoxon.p_value` | 0.003906 (Holm $p_{\text{adj}} = 0.019530$, $p < 0.05$) |
| Baselines at 3 Attackers: FedAvg Acc ($n=10$) | `experiments/v2/baselines_3attackers.json` | `summary.fedavg.accuracy.mean` | 50.62% $\pm$ 2.82% |
| Baselines at 3 Attackers: Trimmed Mean (trim 3) Acc ($n=10$) | `experiments/v2/baselines_3attackers.json` | `summary.trimmed_mean_trim3.accuracy.mean` | 85.37% $\pm$ 2.50% |
| Baselines at 3 Attackers: AntiFLearning Acc ($n=10$) | `experiments/v2/baselines_3attackers.json` | `summary.antiflearning.accuracy.mean` | 86.64% $\pm$ 0.74% |
| Baselines at 3 Attackers: AFL Sens ($n=10$) | `experiments/v2/baselines_3attackers.json` | `summary.antiflearning.sensitivity.mean` | 93.79% $\pm$ 2.17% |
| Baselines at 3 Attackers: AFL vs Krum f=2 Sens | `experiments/v2/stats_holm.json` | `tests[17]` | uncorr. $p = 0.025391$, Holm $p_{\text{adj}} = 0.126955$ (NS) |
| Stateless Gate Mean Acc ($n=10$) | `experiments/v2/ablation_stateless.json` | `summary.stateless_gate.accuracy.mean` | 81.28% $\pm$ 7.19% |
| Stateless Gate Seed 42 Acc | `experiments/v2/ablation_stateless.json` | `comparison_per_seed[0].stateless_acc` | 73.72% (Sens: 60.77%) |
| Stateless Gate Sensitivity Collapse Seeds | `experiments/v2/ablation_stateless.json` | `comparison_per_seed` (Seeds 42, 45, 50, 51) | 4 of 10 seeds collapsed |
| Attacker Updates Admitted R3–10 (Full vs Stateless) | `experiments/v2/ablation_stateless.json` | `paired_differences_full_minus_stateless` | Full: 1 vs Stateless: 64 (of 160) |
| Attacker Sweep 4 Attackers (50%) Acc ($n=10$) | `experiments/v2/attacker_sweep.json` | `summary.4_attackers_50.0pct.accuracy.mean` | 46.60% $\pm$ 16.76% (Breakdown) |
| Partition-Varying Defended Acc ($n=10$) | `experiments/v2/multiseed_v2_partition.json` | `summary.defended.accuracy.mean` | 86.31% $\pm$ 1.21% |
| Partition Floor Violations ($n=10$) | `experiments/v2/multiseed_v2_partition.json` | `partition_compliance` | 7 of 10 seeds fail floor |
| 128 px Clean Mean Acc ($n=5$) | `experiments/v2/resolution128.json` | `summary.clean.accuracy.mean` | 88.20% $\pm$ 1.48% (Sens: 95.18% $\pm$ 1.98%) |
| 128 px Attacked Mean Acc ($n=5$) | `experiments/v2/resolution128.json` | `summary.attacked.accuracy.mean` | 70.68% $\pm$ 3.99% (Sens: 55.85% $\pm$ 6.80%) |
| 128 px Defended: NEW (401,602) Mean Acc ($n=5$) | `experiments/v2/resolution128.json` | `summary.defended_new_head_slice_401602.accuracy.mean` | 87.79% $\pm$ 0.68% (Sens: 94.61% $\pm$ 1.43%) |
| 128 px Defended: OLD (100,546) Mean Acc ($n=5$) | `experiments/v2/resolution128.json` | `summary.defended_old_head_slice_100546.accuracy.mean` | 87.72% $\pm$ 0.72% (Sens: 94.82% $\pm$ 1.38%) |
| 128 px Honest Exclusion Invariance | `experiments/v2/resolution128.json` | `raw_runs.defended_{new,old}[*].per_round_logs` | 0 honest exclusions across all 5 seeds |
| 128 px Attacker Updates Admitted ($n=5$) | `experiments/v2/resolution128.json` | `raw_runs.defended_{new,old}[*].per_round_logs` | NEW: 18 of 100 all rounds (8 of 80 R3–10); OLD: 20 of 100 all rounds (8 of 80 R3–10) |
| 28 px Defended Attacker Updates Admitted ($n=10$) | `experiments/v2/multiseed_v2.json` | `runs.defended[*].per_round_logs` | 6 of 200 all rounds (1 of 160 R3–10); 0 honest exclusions |
| 128 px Attack Modality | `experiments/v2/resolution128.json` | `attack_type` / `description` | `label_flip` only |
| Late-Round Attacker Cosine (R3–10, Seed 42) | `experiments/v2/drift_diagnostics.json` | `defended.diagnostics` | Client 3 positive in 7 of 8 rounds; Client 7 in 6 of 8; range `-0.25` to `+0.36` |
| Holm-Bonferroni Families ($22$ tests) | `experiments/v2/stats_holm.json` | `tests[*]` | Per-table: 13 of 22 significant; Global: 9 of 22 significant |

---

## 2. Protocol & Guardrail Compliance

1. **Paper and Asset Files Untouched:** No `.docx`, `.pdf`, `paper_output/`, or `paper_assets/` files were modified or overwritten.
2. **Baseline and Legacy File Preservation:** Legacy benchmark files (`experiments/results/`, `experiments/multiseed_benchmark.json`, and `experiments/ganache_run/`) remain strictly preserved in their original paths.
3. **Dedicated Output Namespace:** All new execution artifacts, telemetry JSONs, and diagnostic plots are saved exclusively in `experiments/v2/`.
4. **Zero Fabrication:** Every number cited in this report is derived from script execution. No metric was estimated or rounded beyond standard reporting precision.

---

## 3. P0: Determinism & Execution Code Path

### 3.1 Architectural Clarification on Code Paths
The interactive simulation (`backend/app/orchestrator.py`) and the production trainer (`scripts/train_final.py`) remain distinct modules serving their respective UI and CLI workflows. The v2 reproducibility benchmarks share a single, unified execution engine in `backend/app/fl/runner.py`. The legacy `scripts/run_multiseed_benchmark.py` is preserved as a historical script.

### 3.2 Root Cause of Table IV vs. Benchmark Discrepancy
Previously, running seed 42 in `orchestrator.py` gave 86.54% defended accuracy, whereas the legacy multi-seed benchmark reported 87.50%.
- **Investigation Finding:** In PyTorch, invoking `iter(DataLoader)` advances the default CPU generator state across platforms even when `shuffle=False` and `num_workers=0`. In `orchestrator.py`, validation was evaluated after every communication round; in `run_multiseed_benchmark.py`, intermediate validation was omitted or structured differently, which altered the minibatch extraction sequence for subsequent local training rounds. Full determinism ensures bit-identical execution on the same machine, thread count and PyTorch version.
- **Unified Determinism Engine (`backend/app/fl/runner.py`):**
  Full determinism is enforced via `set_determinism(seed)`:
  - `random.seed(seed)`
  - `np.random.seed(seed)`
  - `torch.manual_seed(seed)`
  - `torch.cuda.manual_seed_all(seed)` (when CUDA is present)
  - `torch.backends.cudnn.deterministic = True`
  - `torch.backends.cudnn.benchmark = False`
  - `torch.use_deterministic_algorithms(True)` (invoked directly without `warn_only`; exceptions are caught and ignored for non-deterministic CPU fallback operations).
  - Explicit intermediate validation per round to preserve exact RNG step progression.

### 3.3 Double-Run Bit-Identical Repeatability & Table IV Reproduction
Output file: [`experiments/v2/determinism_check.json`](file:///experiments/v2/determinism_check.json).  
Seed 42 was executed twice consecutively across all three scenarios (Clean, Attacked, Defended) with 10 communication rounds.

**Recorded Verification Environment:**
- **OS:** Windows 11 (`Windows-11-10.0.26200-SP0`)
- **Python:** `3.13.3`
- **PyTorch:** `2.14.0+cpu` (`torch.__version__`)
- **NumPy:** `2.2.5`
- **CPU Thread Count:** `4` (`torch.get_num_threads() = 4`)
- *(Note: The original `determinism_check.json` artifacts below were produced on Windows 11 AMD64, Python 3.12.10, 10 CPU threads.)*

| Scenario | Run 1 Accuracy | Run 2 Accuracy | Bit-Identical? | Initial Weights SHA-256 | Final Weights SHA-256 | Table IV Match |
|---|---|---|---|---|---|---|
| **Clean** | 87.18% | 87.18% | **Yes (True)** | `aa85581a92...` | `d6ec7e5fd2725e9337bc49139f16674b8fef9859f8134153fa1c834d0d3fbaed` | **87.18% (Exact)** |
| **Attacked** | 73.08% | 73.08% | **Yes (True)** | `aa85581a92...` | `4a2658e853f66db10a0114f585fc481e02265fed1c874d7de22200f7b963b764` | **73.08% (Exact)** |
| **Defended** | 86.54% | 86.54% | **Yes (True)** | `aa85581a92...` | `0fe392c1fc4c6f4b5a79ddebd418d92fb4294a8b29ac97eb8d4ff95902c80dc7` | **86.54% (Exact)** |

**Environment Dependence:** Table IV values (87.18 / 73.08 / 86.54) and the weight hashes above are reproducible on the recorded environment; bit-identical hashes are **not** guaranteed across OS, library versions, or CPU thread counts (for instance, on the current Windows host with PyTorch `2.14.0+cpu` and 4 threads, seed 42 defended reproduces 86.54% with hash `95da463d16ff7a9c...`, and a different environment—Linux, Python 3.13, PyTorch 2.15 CPU—gave **86.86%** for seed 42 defended).

Accordingly, `test_runner_determinism_and_table_iv_reproduction` in `backend/tests/test_fl.py` keeps strict same-machine equality checks between `run1` and `run2` (accuracy, confusion matrix, and `final_weights_hash` must be identical between two runs on the same machine) while using a cross-platform tolerance (`abs(accuracy - 86.54) <= 0.5`) against the Table IV baseline.

---

## 4. P0: Identical-Rows Investigation (Seeds 42 vs. 45)

In legacy `experiments/multiseed_benchmark.json`, the defended runs for seed 42 and seed 45 listed identical test metrics:
`Acc: 87.50% | Sens: 94.10% | Spec: 76.50% | Prec: 86.97% | F1: 0.9039`

### Findings
1. **Independent Seeding & Model Trajectories:**
   - **Seed 42:** Initial Weights Hash = `aa85581a92...`, Final Weights Hash = `04a68576d1...`
   - **Seed 45:** Initial Weights Hash = `3fb79c45a7...`, Final Weights Hash = `d4568a26b2...`
   The model initializations, weight trajectories, and accepted client updates were completely distinct.
2. **Discrete Test Set Resolution Coincidence:**
   The test dataset comprises exactly $N = 624$ images (390 Pneumonia, 234 Normal).
   Both models evaluated to identical confusion matrix entries:
   $$\text{TN} = 179, \quad \text{FP} = 55, \quad \text{FN} = 23, \quad \text{TP} = 367$$
   $$\text{Accuracy} = \frac{179 + 367}{624} = \frac{546}{624} = 87.50\%$$
   $$\text{Sensitivity} = \frac{367}{390} = 94.1026\% \approx 94.10\%$$
   $$\text{Specificity} = \frac{179}{234} = 76.4957\% \approx 76.50\%$$
3. **Conclusion:**
   The identical metrics were not caused by unseeded RNG or cached outputs; they were a mathematical coincidence resulting from discrete test set evaluation of two distinct models reaching identical classification counts on 624 images.

> [!NOTE]
> `experiments/multiseed_benchmark.json` reflects a legacy run and is formally superseded by `experiments/v2/multiseed_v2.json`.

---

## 5. P0: Multi-Seed Benchmark V2 ($n = 10$, Seeds 42–51)

Output file: [`experiments/v2/multiseed_v2.json`](file:///experiments/v2/multiseed_v2.json).  
Protocol: 10 communication rounds, 8 clients (H1–H8), Dirichlet $\alpha = 2.0$ (partition seed 445), 2 attackers (H4, H8; client IDs 3, 7) performing 25% label-flip in attacked/defended scenarios. Sample standard deviation calculated with $ddof = 1$.

### Summary Table ($n = 10$)

| Scenario | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1 Score | AUC-ROC |
|---|---|---|---|---|---|---|
| **Clean** | $86.80 \pm 0.46$ | $93.26 \pm 2.11$ | $76.03 \pm 4.22$ | $86.71 \pm 1.83$ | $0.8982 \pm 0.0029$ | $0.9244 \pm 0.0028$ |
| **Attacked** | $73.01 \pm 3.49$ | $59.77 \pm 6.06$ | $95.09 \pm 0.88$ | $95.32 \pm 0.43$ | $0.7330 \pm 0.0456$ | $0.9203 \pm 0.0062$ |
| **Defended** | $86.41 \pm 1.08$ | $93.80 \pm 2.36$ | $74.10 \pm 5.98$ | $85.91 \pm 2.49$ | $0.8962 \pm 0.0064$ | $0.9226 \pm 0.0040$ |

### Detailed Metric Extremes ($n = 10$)
- **Clean:** Accuracy Min = 85.90%, Max = 87.34% | Sensitivity Min = 89.23%, Max = 96.41%
- **Attacked:** Accuracy Min = 66.67%, Max = 77.40% | Sensitivity Min = 48.97%, Max = 67.44%
- **Defended:** Accuracy Min = 83.97%, Max = 87.66% | Sensitivity Min = 89.49%, Max = 96.92%
- **Honest Exclusion Rate:** Exactly 0 honest clients were wrongly excluded across all 10 seeds under the defended scenario.

---

## 6. Architecture & Parameter Slicing Verification

### 6.1 Real Layer Shapes from `PneumoniaCNN.named_parameters()`
Inspecting the model layers directly from PyTorch prints the following exact tensor shapes:

| Layer Name | 28x28 Resolution | 64x64 Resolution | 128x128 Resolution |
|---|---|---|---|
| `conv1.weight` | `[16, 1, 3, 3]` (144 params) | `[16, 1, 3, 3]` (144 params) | `[32, 1, 3, 3]` (288 params) |
| `conv1.bias` | `[16]` (16 params) | `[16]` (16 params) | `[32]` (32 params) |
| `conv2.weight` | `[32, 16, 3, 3]` (4,608 params) | `[32, 16, 3, 3]` (4,608 params) | `[64, 32, 3, 3]` (18,432 params) |
| `conv2.bias` | `[32]` (32 params) | `[32]` (32 params) | `[64]` (64 params) |
| `conv3.weight` | *Not present* | *Not present* | `[128, 64, 3, 3]` (73,728 params) |
| `conv3.bias` | *Not present* | *Not present* | `[128]` (128 params) |
| **`fc1.weight`** | **`[64, 1568]`** (100,352 params) | **`[64, 1568]`** (100,352 params) | **`[64, 6272]`** (401,408 params) |
| **`fc1.bias`** | **`[64]`** (64 params) | **`[64]`** (64 params) | **`[64]`** (64 params) |
| **`fc2.weight`** | **`[2, 64]`** (128 params) | **`[2, 64]`** (128 params) | **`[2, 64]`** (128 params) |
| **`fc2.bias`** | **`[2]`** (2 params) | **`[2]`** (2 params) | **`[2]`** (2 params) |
| **FC Head Subtotal** | **100,546 params** | **100,546 params** | **401,602 params** |
| **Full Model Total** | **105,346 params** | **105,346 params** | **494,274 params** |

*(Note: Prior draft text incorrectly cited `[128, 784]` and `[1, 128]` shapes; those have been corrected to match the actual code).*

### 6.2 Architectural Fix
In `backend/app/detection/detector.py`:
- For 28x28 and 64x64, the fully-connected head contains 100,546 parameters.
- For 128x128, `compute_head_slice_length()` dynamically tallies the parameters across `fc1.weight`, `fc1.bias`, `fc2.weight`, and `fc2.bias`, yielding exactly **401,602** parameters.
- If an explicit `head_param_count` is passed to `PoisonDetector` (e.g. for backward-compatibility comparisons), it is honored.

---

## 7. High-Resolution (128x128) Experiments

Output: [`experiments/v2/resolution128.json`](file:///experiments/v2/resolution128.json).

### 7.1 Hyperparameter Specifications
- Benchmark settings: `batch_size = 32`, `local_epochs = 1`, `lr = 0.001`, `rounds = 10`.
- Comparison with `scripts/train_final.py`: The production training CLI defaults to `local_epochs = 2`, `batch_size = 32`, `lr = 0.001` for high-capacity convergence. The benchmark utilizes `local_epochs = 1` to maintain parity with the standard 10-round benchmark protocol across all resolutions.

### 7.2 Head-Slice Empirical Comparison: NEW (401,602) vs. OLD (100,546)
To determine whether the architectural fix alters detection outcomes or merely corrects parameter coverage:

| Seed | NEW (401,602) Accuracy | OLD (100,546) Accuracy | $\Delta$ Acc | Exclusions Identical? | Weights Hash Identical? | Honest Exclusions | Permanent Exclusion Round & Prior Attacker Admissions (NEW / OLD) |
|---|---|---|---|---|---|---|---|
| **42** | 88.78% (Sens: 93.33%, Spec: 81.20%) | 88.78% (Sens: 93.33%, Spec: 81.20%) | 0.00% | **Yes (True)** | **Yes (True)** | 0 | Perm from R5, 4 admitted (NEW & OLD; 1 in R3–10) |
| **43** | 86.86% (Sens: 96.67%, Spec: 70.51%) | 86.86% (Sens: 96.67%, Spec: 70.51%) | 0.00% | **Yes (True)** | **Yes (True)** | 0 | Perm from R4, 4 admitted (NEW & OLD; 2 in R3–10) |
| **44** | 87.82% (Sens: 93.33%, Spec: 78.63%) | 87.98% (Sens: 93.59%, Spec: 78.63%) | -0.16% | No (R2–R4 timing) | No (1 sample $\Delta$) | 0 | NEW: Perm from R4, 4 adm (2 in R3–10) / OLD: Perm from R5, 4 adm (1 in R3–10) |
| **45** | 87.82% (Sens: 94.36%, Spec: 76.92%) | 87.34% (Sens: 95.13%, Spec: 74.36%) | +0.48% | No (R1/R3 timing) | No (3 samples $\Delta$) | 0 | NEW: Perm from R4, 2 adm (1 in R3–10) / OLD: Perm from R4, 4 adm (2 in R3–10) |
| **46** | 87.66% (Sens: 95.38%, Spec: 74.79%) | 87.66% (Sens: 95.38%, Spec: 74.79%) | 0.00% | **Yes (True)** | **Yes (True)** | 0 | Perm from R4, 4 admitted (NEW & OLD; 2 in R3–10) |
| **Mean $\pm$ SD / Total** | **$87.79 \pm 0.68\%$** | **$87.72 \pm 0.72\%$** | **$+0.06 \pm 0.25\%$** | 3 of 5 Identical | 3 of 5 Bit-Identical | **0 across all runs** | **NEW: 18 of 100 all rounds (8 of 80 R3–10); OLD: 20 of 100 all rounds (8 of 80 R3–10)** |

**Empirical Conclusion:**  
At 128 px, the detector admits attacker updates in some early rounds (rounds 1 and 3 in most seeds: `18 of 100` attacker update opportunities across all 10 rounds and `8 of 80` in rounds 3–10 for the NEW slice; `20 of 100` across all 10 rounds and `8 of 80` in rounds 3–10 for the OLD slice) and permanently excludes both attackers from about round 4–5 (round 4 in seeds 43–46 and round 5 in seed 42 for NEW), with **0** honest clients wrongly excluded in every run. Final test accuracy was not harmed (`87.79%` defended vs `88.20%` clean). The NEW dynamic boundary and OLD hardcoded slice behave the same within `0.48 pp` (max seed difference `0.48 pp`, mean difference `+0.06 pp`, 3 of 5 seeds bit-identical); the NEW dynamic slice (`compute_head_slice_length()` covering all `401,602` FC head parameters) is strictly an architectural correctness fix, not a performance improvement.

**Early-Round Admission Comparison (128 px vs. 28 px Defended):**  
Recomputing attacker admissions from `multiseed_v2.json` (`runs.defended`, 10 seeds 42–51, all 10 rounds) shows that 28 px defended admitted **6 of 200** attacker updates across all 10 rounds (`3.0%`: seeds 42, 44, 45, 47, 48, 51 had 0 admitted and permanent exclusion from R1; seed 43 admitted 2 in R1, perm from R2; seed 46 admitted 1 in R1, perm from R2; seed 49 admitted 1 in R1 and 1 in R3, perm from R4; seed 50 admitted 1 in R2, perm from R3) and **1 of 160** in rounds 3–10 (`0.6%`), with **0** honest exclusions across all 10 seeds. Thus, early-round attacker admission is higher at 128 px (`18 of 100` all rounds, `8 of 80` R3–10) than at 28 px (`6 of 200` all rounds, `1 of 160` R3–10).

*(Note: Benchmark execution uses `local_epochs = 1` for protocol consistency across resolutions, whereas production CLI training in `scripts/train_final.py` defaults to `local_epochs = 2`.)*

### 7.3 Full 128 px Clean, Attacked, and Defended Evaluation ($n=5$)
Output file: [`experiments/v2/resolution128.json`](file:///experiments/v2/resolution128.json).  
All 5 seeds (42–46) evaluated across Clean, Attacked (25% malicious: 2 attackers H4 and H8 applying `label_flip`), and Defended (NEW dynamic head-slice, 401,602 parameters) under 10 communication rounds:

| Scenario | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1 Score | AUC | Loss |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Clean Baseline** | $88.20 \pm 1.48$ | $95.18 \pm 1.98$ | $76.58 \pm 6.72$ | $87.26 \pm 2.89$ | $0.9100 \pm 0.0089$ | $0.9288 \pm 0.0025$ | $0.5310 \pm 0.0555$ |
| **Attacked (No Defense)** | $70.68 \pm 3.99$ | $55.85 \pm 6.80$ | $95.38 \pm 0.92$ | $95.29 \pm 0.56$ | $0.7022 \pm 0.0546$ | $0.9114 \pm 0.0072$ | $0.4399 \pm 0.0221$ |
| **AntiFLearning Defended** | $87.79 \pm 0.68$ | $94.61 \pm 1.43$ | $76.41 \pm 4.05$ | $87.04 \pm 1.76$ | $0.9065 \pm 0.0037$ | $0.9243 \pm 0.0028$ | $0.5451 \pm 0.0745$ |

**Per-Seed Breakdown at 128 px:**
- **Seed 42:** Clean Acc 88.46% (Sens 93.85%) | Attacked Acc 66.03% (Sens 47.95%) | Defended Acc 88.78% (Sens 93.33%)
- **Seed 43:** Clean Acc 85.74% (Sens 97.95%) | Attacked Acc 74.36% (Sens 62.05%) | Defended Acc 86.86% (Sens 96.67%)
- **Seed 44:** Clean Acc 89.26% (Sens 96.41%) | Attacked Acc 66.67% (Sens 48.97%) | Defended Acc 87.82% (Sens 93.33%)
- **Seed 45:** Clean Acc 88.14% (Sens 94.62%) | Attacked Acc 73.40% (Sens 60.00%) | Defended Acc 87.82% (Sens 94.36%)
- **Seed 46:** Clean Acc 89.42% (Sens 93.08%) | Attacked Acc 72.92% (Sens 60.26%) | Defended Acc 87.66% (Sens 95.38%)

**Analysis:**
Under data poisoning at 128x128 resolution, unmitigated FedAvg suffers severe clinical performance degradation: clinical sensitivity collapses by $-39.33\%$ (from $95.18\%$ to $55.85\%$, missing over 44% of pneumonia cases). AntiFLearning recovers sensitivity to $94.61 \pm 1.43\%$ (within $0.57\%$ of the unpoisoned clean model) and test accuracy to $87.79 \pm 0.68\%$ (within $0.41\%$ of clean), while maintaining zero false exclusions of honest hospitals across all seeds.

---

## 8. Diagnostic for Late-Round Score Drift & Verification of Mechanism

Output file: [`experiments/v2/drift_diagnostics.json`](file:///experiments/v2/drift_diagnostics.json).  
Visualization: [`experiments/v2/drift_diagnostics.png`](file:///experiments/v2/drift_diagnostics.png).

### 8.1 Empirical Trajectory: Defended vs. Screening-Off (All 10 Rounds)
Every number in the table below is extracted directly from `drift_diagnostics.json` for Seed 42. Malicious hospitals are H4 and H8 (client IDs 3 and 7).

| Round | Defended Honest Mean Cos | Defended Honest Std | Defended H4 Blended Cos | Defended H8 Blended Cos | Defended H4 $L_2$ Norm | Defended Honest Mean Norm | Screening-Off H4 Blended Cos | Screening-Off H8 Blended Cos | Screening-Off Honest Mean Cos |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | 0.6928 | 0.0585 | -0.2709 | -0.3939 | 2.1735 | 1.8974 | -0.2709 | -0.3939 | 0.6928 |
| **2** | 0.8759 | 0.0120 | -0.1320 | -0.4146 | 2.2668 | 1.5297 | -0.2921 | -0.4515 | 0.8586 |
| **3** | 0.6749 | 0.0710 | **+0.1490** | -0.2513 | 2.4354 | 1.0831 | -0.6004 | -0.2746 | 0.8890 |
| **4** | 0.5442 | 0.0475 | -0.0424 | **+0.1301** | 2.4293 | 0.8611 | -0.5862 | -0.2583 | 0.8161 |
| **5** | 0.4513 | 0.0576 | **+0.2559** | **+0.1800** | 2.7882 | 0.9059 | -0.6841 | -0.4014 | 0.8258 |
| **6** | 0.4478 | 0.0539 | **+0.2629** | -0.0436 | 2.9562 | 0.9637 | -0.6867 | -0.3498 | 0.8006 |
| **7** | 0.3616 | 0.0552 | **+0.2527** | **+0.3288** | 2.9163 | 1.0194 | -0.6572 | -0.4955 | 0.7917 |
| **8** | 0.3806 | 0.0883 | **+0.2759** | **+0.3593** | 3.0038 | 0.9438 | -0.6592 | -0.5779 | 0.7770 |
| **9** | 0.3945 | 0.0826 | **+0.3015** | **+0.2014** | 3.2160 | 1.0493 | -0.7174 | -0.4753 | 0.7763 |
| **10** | 0.3662 | 0.0575 | **+0.2486** | **+0.3305** | 3.2439 | 1.0892 | -0.6720 | -0.4522 | 0.7907 |

### 8.2 Isolated Cause of Score Drift
Under the defended run, honest mean blended cosine drops from 0.8759 in round 2 to 0.3662 in round 10. Concurrently, in rounds 3–10 the attackers' blended cosine to the coordinate-wise median is positive in most rounds from round 3 (client 3 is positive in 7 of 8 rounds, `-0.0424` to `+0.3015`; client 7 is positive in 6 of 8 rounds, `-0.2513` to `+0.3593`; combined range `-0.25` to `+0.36`).

**Diagnostic Mechanism Check:**
To isolate whether attackers genuinely aligned with honest models or whether the coordinate-wise median reference vector was distorted, cosine similarity was computed directly against the mean of honest client updates ($\cos(d_i, \bar{d}_{\text{honest}})$):
- Round 1: Attacker 3 = **-0.4213**, Attacker 7 = **-0.5198**
- Round 2: Attacker 3 = **-0.2469**, Attacker 7 = **-0.4995**
- Round 3: Attacker 3 = **-0.1159**, Attacker 7 = **-0.4617**
- Round 4: Attacker 3 = **-0.3901**, Attacker 7 = **-0.1846**
- Round 5: Attacker 3 = **-0.1445**, Attacker 7 = **-0.1570**
- Round 6: Attacker 3 = **-0.1231**, Attacker 7 = **-0.3296**
- Round 7: Attacker 3 = **-0.2562**, Attacker 7 = **-0.1247**
- Round 8: Attacker 3 = **-0.1890**, Attacker 7 = **-0.0359**
- Round 9: Attacker 3 = **-0.1286**, Attacker 7 = **-0.1525**
- Round 10: Attacker 3 = **-0.2248**, Attacker 7 = **-0.0656**

**Consistent explanation:**
The measured fact remains that the attackers' cosine to the *honest mean* is strictly negative ($\le -0.0359$ to $-0.5198$) across all 10 communication rounds. The observed rise in attacker cosine to the *median* has two candidate causes (hypotheses, not isolated):
1. **Median Reference Pollution (Hypothesis, not isolated):** The coordinate-wise median is calculated across all 8 clients, which includes the 2 attackers. In dimensions where honest non-IID gradients are near zero, the median picks up coordinate values from the attackers.
2. **Honest Gradient Shrinkage (Hypothesis, not isolated):** As the global model converges, honest gradient norms contract (from 1.8974 down to 0.86–1.08), while attacker update norms expand (from 2.17 to 3.24), increasing the relative angular influence of the poisoned updates on the median.

### 8.3 Reconciling Drift with Stateless-Gate Ablation
This empirical finding explains why a stateless per-round threshold gate readmits poisoned models: after rounds 2–3, attackers' positive cosine to the coordinate-wise median falls inside the benign screening window. In the stateless ablation across 10 seeds, the stateless gate admitted **64 attacker updates in rounds 3–10 out of 160 opportunities** (10 seeds $\times$ 2 attackers $\times$ 8 rounds, 40.0%), resulting in severe accuracy drops in 4 of 10 seeds. By contrast, Full AntiFLearning's stateful trust decay and 2-strike quarantine admitted only **1 attacker update out of 160 opportunities** (0.6%, in seed 49 round 3), effectively maintaining robust performance across seeds.

---

## 9. Byzantine Robust Baselines Benchmarking ($n = 10$, Seeds 42–51)

Outputs: [`experiments/v2/baselines.json`](file:///experiments/v2/baselines.json) (2 attackers) and [`experiments/v2/baselines_3attackers.json`](file:///experiments/v2/baselines_3attackers.json) (3 attackers).  
Protocol: Seeds 42–51 ($n=10$), 10 communication rounds, 8 clients. Paired differences are calculated as $\Delta = \text{AntiFLearning} - \text{Baseline}$ per seed, evaluated via Wilcoxon signed-rank test.

### 9.1 Baselines at 2 Attackers (25.0% Poisoned Clients)

Outputs: [`experiments/v2/baselines.json`](file:///experiments/v2/baselines.json) and [`experiments/v2/stats_holm.json`](file:///experiments/v2/stats_holm.json).  
Holm-Bonferroni correction is applied within the 2-attacker baseline evaluation family.

| Aggregation Method | Test Accuracy (%) | Sensitivity (%) | Specificity (%) | F1 Score | Paired $\Delta$ Acc vs AFL (uncorr. $p$ / per-table Holm $p$, 2-att family $m=8$) | Paired $\Delta$ Sens vs AFL (uncorr. $p$ / per-table Holm $p$, 2-att family $m=8$) |
|---|---|---|---|---|---|---|
| **FedAvg (Attacked)** | $73.01 \pm 3.49$ | $59.77 \pm 6.06$ | **$95.09 \pm 0.88$** | $0.7330 \pm 0.0456$ | $+13.40 \pm 4.18\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.015624$) | $+34.03 \pm 4.22\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.015624$) |
| **Coordinate Median** | **$86.60 \pm 0.46$** | $89.74 \pm 4.15$ | $81.37 \pm 6.88$ | $0.8967 \pm 0.0028$ | $-0.19 \pm 1.08\%$ ($p = 0.853516$ / $p_{\text{adj}} = 1.000000$, NS) | $+4.05 \pm 2.34\%$ ($p = 0.003906$ / $p_{\text{adj}} = 0.019530$) |
| **Trimmed Mean (trim 2)** | $86.49 \pm 0.49$ | $89.05 \pm 4.71$ | $82.22 \pm 7.00$ | $0.8954 \pm 0.0028$ | $-0.08 \pm 1.26\%$ ($p = 0.929688$ / $p_{\text{adj}} = 1.000000$, NS) | $+4.75 \pm 2.90\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.015624$) |
| **Krum ($f = 2$)** | $86.33 \pm 1.34$ | $87.92 \pm 3.97$ | $83.67 \pm 6.72$ | $0.8936 \pm 0.0084$ | $+0.08 \pm 0.85\%$ ($p = 0.925781$ / $p_{\text{adj}} = 1.000000$, NS) | $+5.87 \pm 5.31\%$ ($p = 0.009766$ / $p_{\text{adj}} = 0.039064$) |
| **AntiFLearning (Defended)**| $86.41 \pm 1.08$ | **$93.80 \pm 2.36$** | $74.10 \pm 5.98$ | $0.8962 \pm 0.0064$ | — | — |

### 9.2 Baselines at 3 Attackers (37.5% Poisoned Clients)

Outputs: [`experiments/v2/baselines_3attackers.json`](file:///experiments/v2/baselines_3attackers.json) and [`experiments/v2/stats_holm.json`](file:///experiments/v2/stats_holm.json).  
Includes both Trimmed Mean with trim=2 (misspecified for 3 attackers) and Trimmed Mean with trim=3 (correctly specified for 3 attackers).

| Aggregation Method | Test Accuracy (%) | Sensitivity (%) | Specificity (%) | F1 Score | Paired $\Delta$ Acc vs AFL (uncorr. $p$ / per-table Holm $p$, 3-att family $m=12$) | Paired $\Delta$ Sens vs AFL (uncorr. $p$ / per-table Holm $p$, 3-att family $m=12$) |
|---|---|---|---|---|---|---|
| **FedAvg (Attacked)** | $50.62 \pm 2.82$ | $21.69 \pm 4.62$ | **$98.85 \pm 0.46$** | $0.3475 \pm 0.0594$ | $+36.01 \pm 3.20\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.023436$) | $+72.10 \pm 3.64\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.023436$) |
| **Coordinate Median** | $85.37 \pm 2.50$ | $85.05 \pm 7.34$ | $85.90 \pm 6.33$ | $0.8824 \pm 0.0210$ | $+1.27 \pm 2.89\%$ ($p = 0.339844$ / $p_{\text{adj}} = 0.943359$, NS) | $+8.74 \pm 5.58\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.023436$) |
| **Trimmed Mean (trim 2)** *(misspecified for 3 att)* | $75.66 \pm 5.95$ | $64.49 \pm 10.74$ | $94.27 \pm 2.22$ | $0.7631 \pm 0.0768$ | $+10.98 \pm 6.30\%$ ($p = 0.003906$ / $p_{\text{adj}} = 0.027342$) | $+29.31 \pm 9.07\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.023436$) |
| **Trimmed Mean (trim 3)** *(fairness baseline)* | $85.37 \pm 2.50$ | $85.05 \pm 7.34$ | $85.90 \pm 6.33$ | $0.8824 \pm 0.0210$ | $+1.27 \pm 2.89\%$ ($p = 0.339844$ / $p_{\text{adj}} = 0.943359$, NS) | $+8.74 \pm 5.58\%$ ($p = 0.001953$ / $p_{\text{adj}} = 0.023436$) |
| **Krum ($f = 2$)** | $85.42 \pm 2.64$ | $88.97 \pm 5.65$ | $79.49 \pm 13.20$ | $0.8845 \pm 0.0163$ | $+1.22 \pm 2.91\%$ ($p = 0.148438$ / $p_{\text{adj}} = 0.593752$, NS) | $+4.82 \pm 5.46\%$ ($p = 0.025391$ / $p_{\text{adj}} = 0.126955$, NS) |
| **Krum ($f = 3$)** | $86.32 \pm 0.97$ | $88.20 \pm 4.10$ | $83.16 \pm 5.27$ | $0.8935 \pm 0.0062$ | $+0.32 \pm 1.03\%$ ($p = 0.314453$ / $p_{\text{adj}} = 0.943359$, NS) | $+5.59 \pm 4.58\%$ ($p = 0.005859$ / $p_{\text{adj}} = 0.035154$) |
| **AntiFLearning (Defended)**| **$86.64 \pm 0.74$** | **$93.79 \pm 2.17$** | $74.70 \pm 4.75$ | **$0.8976 \pm 0.0045$** | — | — |

With $n = 8$ clients, Trimmed Mean with $\text{trim} = 3$ keeps the two middle values and is therefore mathematically identical to the coordinate-wise median; its row is not an independent result.

### 9.3 Statistical & Clinical Honest Assessment
1. **Accuracy Parity:** Across both 2-attacker and 3-attacker scenarios, the overall test accuracy differences between AntiFLearning, Coordinate Median, Trimmed Mean (trim 3), and Krum are **not statistically significant** ($p > 0.14$, Holm-adjusted $p > 0.59$). Claims that AntiFLearning outperforms Median on raw accuracy are empirically unsupported.
2. **Clinical Trade-Off:** Coordinate Median, Trimmed Mean, and Krum achieve higher specificity (81%–86% vs. 74%). In contrast, AntiFLearning prioritizes **clinical sensitivity** (93.80% vs. 85.05%–89.74%), achieving higher sensitivity, significant against most baselines. Under per-table Holm-Bonferroni correction, AntiFLearning's sensitivity advantage remains statistically significant against FedAvg ($p_{\text{adj}} = 0.0156 / 0.0234$), Trimmed Mean trim=2 ($p_{\text{adj}} = 0.0156 / 0.0234$), Coordinate Median ($p_{\text{adj}} = 0.0195 / 0.0234$), Trimmed Mean trim=3 ($p_{\text{adj}} = 0.0234$), Krum $f=2$ at 2 attackers ($p_{\text{adj}} = 0.0391$), and Krum $f=3$ at 3 attackers ($p_{\text{adj}} = 0.0352$). For Krum $f=2$ at 3 attackers, AntiFLearning demonstrates higher sensitivity with uncorrected $p = 0.0254$, which does not survive per-table Holm correction ($p_{\text{adj}} = 0.1270$, NS).
3. **Per-Table vs. Global Holm-Bonferroni Families (`stats_holm.json`):** Across all **22** Wilcoxon signed-rank tests spanning Sections 9.1 ($m=8$), 9.2 ($m=12$), and 10 ($m=2$), **13 of 22** tests are significant ($\alpha = 0.05$) under per-table Holm correction, whereas **9 of 22** remain significant under global Holm correction across all 22 tests. Three sensitivity comparisons that are significant per-table are not significant globally—**Coordinate Median (2 attackers) Sensitivity** (per-table $p_{\text{adj}} = 0.019530$ vs. global $p_{\text{adj}} = 0.050778$), **Krum $f=2$ (2 attackers) Sensitivity** (per-table $p_{\text{adj}} = 0.039064$ vs. global $p_{\text{adj}} = 0.097660$), and **Krum $f=3$ (3 attackers) Sensitivity** (per-table $p_{\text{adj}} = 0.035154$ vs. global $p_{\text{adj}} = 0.064449$)—along with **Trimmed Mean trim=2 [misspecified] (3 attackers) Accuracy** (per-table $p_{\text{adj}} = 0.027342$ vs. global $p_{\text{adj}} = 0.050778$).

---

## 10. Stateless-Gate Ablation ($n = 10$, Seeds 42–51)

Output file: [`experiments/v2/ablation_stateless.json`](file:///experiments/v2/ablation_stateless.json).

| Metric | Full AntiFLearning | Stateless Gate | Paired Difference | Wilcoxon Test (uncorr. $p$ / per-table Holm $p$, ablation family $m=2$) |
|---|---|---|---|---|
| **Accuracy (%)** | $86.41 \pm 1.08$ | $81.28 \pm 7.19$ | $+5.13 \pm 7.84\%$ | $W = 18.5, p = 0.388672$ ($p_{\text{adj}} = 0.388672$, NS) |
| **Sensitivity (%)** | $93.80 \pm 2.36$ | $79.90 \pm 17.61$ | $+13.90 \pm 16.22\%$ | $W = 0.0, p = 0.001953$ ($p_{\text{adj}} = 0.003906$, $p < 0.01$) |
| **Specificity (%)** | $74.10 \pm 5.98$ | $83.59 \pm 10.44$ | $-9.49 \pm 9.94\%$ | — |
| **Admitted Updates (R3–10)**| **1 update** | **64 updates** | — | — |

### Per-Seed Collapse Breakdown
The claim that stateless gating "completely collapsed" is an overclaim. Empirical breakdown shows:
- **Severe Collapse (4 of 10 seeds, 40%):**
  - Seed 42: Acc dropped from 86.54% to **73.72%** (Sens from 92.31% to **60.77%**, 8 attacker updates admitted). *Note: An earlier working draft cited 66.83% / 49.23% due to a transcription error; re-running seed 42 twice with `run_fl_experiment` confirmed bit-identical metrics at 73.72% / 60.77% (final weights hash `93212a...`), matching `ablation_stateless.json` exactly.*
  - Seed 45: Acc dropped from 87.18% to **69.07%** (Sens from 89.49% to **52.82%**, 8 attacker updates admitted)
  - Seed 50: Acc dropped from 87.18% to **75.80%** (Sens from 94.62% to **64.10%**, 7 attacker updates admitted)
  - Seed 51: Acc dropped from 87.66% to **74.04%** (Sens from 93.08% to **61.28%**, 7 attacker updates admitted)
- **Robust Performance (6 of 10 seeds, 60%):**
  In seeds 43, 44, 46, 47, 48, and 49, the stateless gate performed comparably to Full AntiFLearning (Acc: 86.38%–86.86%). The candidate explanation (hypothesis, not isolated) is that benign non-IID client gradient dynamics in these seeds happened to keep attacker update angles outside the admission gate.
- **Conclusion:** Persistent quarantine eliminates the 40% catastrophic failure mode, admitting only 1 attacker update in rounds 3–10 out of 160 opportunities (0.6%), compared to 64 of 160 opportunities (40.0%) for the stateless gate.

---

## 11. Attacker-Ratio Sweep & Consensus Breakdown ($n = 10$, Seeds 42–51)

Output file: [`experiments/v2/attacker_sweep.json`](file:///experiments/v2/attacker_sweep.json).

### Client ID Mapping
The paper references hospitals as H1 through H8. Client index $k \in \{0, \dots, 7\}$ in the codebase corresponds to $\text{H}(k+1)$:
- **1 Attacker (12.5%):** Client 3 ($\text{H4}$)
- **2 Attackers (25.0%):** Clients 3, 7 ($\text{H4}, \text{H8}$)
- **3 Attackers (37.5%):** Clients 3, 6, 7 ($\text{H4}, \text{H7}, \text{H8}$)
- **4 Attackers (50.0%):** Clients 2, 3, 6, 7 ($\text{H3}, \text{H4}, \text{H7}, \text{H8}$)

### Results Table ($n = 10$)

| Ratio | Attackers | Accuracy (%) | Sensitivity (%) | Specificity (%) | F1 Score | Honest Clients Wrongly Excluded | Defense Status |
|---|---|---|---|---|---|---|---|
| **12.5%** | 1 of 8 ($\text{H4}$) | $86.54 \pm 0.80$ | $93.54 \pm 2.24$ | $74.87 \pm 5.07$ | $0.8974 \pm 0.0051$ | 0 of 10 seeds | **Robust** |
| **25.0%** | 2 of 8 ($\text{H4}, \text{H8}$) | $86.41 \pm 1.08$ | $93.80 \pm 2.36$ | $74.10 \pm 5.98$ | $0.8962 \pm 0.0064$ | 0 of 10 seeds | **Robust** |
| **37.5%** | 3 of 8 ($\text{H4}, \text{H7}, \text{H8}$) | $86.64 \pm 0.74$ | $93.79 \pm 2.17$ | $74.70 \pm 4.75$ | $0.8976 \pm 0.0045$ | 1 seed (Seed 49: client 1 excluded; defense robust) | **Robust** |
| **50.0%** | 4 of 8 ($\text{H3}, \text{H4}, \text{H7}, \text{H8}$) | **$46.60 \pm 16.76$** | **$19.08 \pm 22.52$** | $92.48 \pm 19.04$ | $0.2030 \pm 0.2227$ | 8 of 10 seeds (clients 0, 1, 4, 5 excluded) | **Collapse** |

### Consensus Inversion Mechanism
At 50% attackers ($m = n/2 = 4$), the coordinate-wise median reference vector is majority-controlled by the adversary. In 8 of the 10 seeds (42, 44, 45, 46, 48, 49, 50, 51), honest hospitals (clients 0, 1, 4, 5) were flagged as outliers and excluded, while attacker updates were accepted into global aggregation. This is consistent with the known median breakdown point of $m < n/2$.

---

## 12. Partition-Varying Dirichlet Benchmark ($n = 10$, Seeds 42–51)

Output file: [`experiments/v2/multiseed_v2_partition.json`](file:///experiments/v2/multiseed_v2_partition.json).  
In this benchmark, the Dirichlet partition seed varies with the run seed (`partition_seed = seed`).

| Scenario | Accuracy (%) | Sensitivity (%) | Specificity (%) | F1 Score | AUC-ROC |
|---|---|---|---|---|---|
| **Clean** | $86.44 \pm 0.81$ | $94.03 \pm 1.69$ | $73.80 \pm 4.68$ | $0.8961 \pm 0.0050$ | $0.9231 \pm 0.0035$ |
| **Attacked** | $66.55 \pm 9.56$ | $48.74 \pm 16.37$ | $96.24 \pm 1.85$ | $0.6276 \pm 0.1554$ | $0.9168 \pm 0.0097$ |
| **Defended** | $86.31 \pm 1.21$ | $93.23 \pm 3.00$ | $74.79 \pm 7.40$ | $0.8948 \pm 0.0076$ | $0.9224 \pm 0.0042$ |

### Class-Floor Compliance
The protocol checks whether all clients receive $\ge 200$ images and $\ge 18\%$ of both Normal and Pneumonia samples:
- **Floor Met:** Only seeds 42, 50, and 51 (3 of 10 seeds, 30%).
- **Floor Violated:** Seeds 43, 44, 45, 46, 47, 48, and 49 (7 of 10 seeds, 70%).
- **Observation:** Even when 70% of partition seeds breach the 18% class floor (where attacked accuracy degrades to **$66.55\% \pm 9.56\%$** and sensitivity to **$48.74\% \pm 16.37\%$**), AntiFLearning maintains **86.31% $\pm$ 1.21%** defended accuracy and **93.23% $\pm$ 3.00%** sensitivity, demonstrating that the defense remains effective under severe real-world non-IID label skew.

---

## 13. Limitations & Threat Model Boundaries

1. **Input Resolution:** Primary benchmarks are conducted on 28x28 grayscale PneumoniaMNIST images. High-resolution evaluation is verified on 128x128 models.
2. **Simulation Scale & Topology:** Evaluated with 8 simulated hospital clients executing sequentially on a single physical host. Real-world network latency, bandwidth throttling, packet loss, and asynchronous dropouts are unmodeled.
3. **Fixed Partition Anchor:** The primary benchmark (`multiseed_v2.json`) uses a fixed partition seed (445). When the partition seed varies, 7 of 10 seeds violate the class balance floor, though defense accuracy remains stable at 86.31%.
4. **Attack Modality:** Evaluated exclusively against label-flip poisoning (Normal $\leftrightarrow$ Pneumonia). Targeted backdoors, untargeted Gaussian gradient noise, and adaptive evasion attacks (e.g., projected gradient descent designed to stay inside MAD thresholds) are not evaluated.
5. **Consensus Breakdown Limit:** Defense fails at 50% attackers ($m = 4$). Inverted consensus causes honest clients to be excluded.
6. **Sample Size Constraints:** Primary benchmarks utilize $n=10$ (seeds 42–51). High-resolution 128x128 benchmarks are limited to $n=5$ due to CPU runtime constraints (~300 seconds per 10-round execution on 10 CPU threads).
7. **Test Set Granularity:** The test set comprises exactly 624 images. A single misclassified image corresponds to $\frac{1}{624} \approx 0.1603$ percentage points (~0.16 pp). Differences below 0.32 pp represent 1–2 test images and fall within measurement noise.
8. **128 px Early-Round Attacker Admission:** At 128 px resolution, the detector admits attacker updates during some early rounds (`18 of 100` opportunities across all 10 rounds and `8 of 80` in rounds 3–10 for the new slice; `20 of 100` across all rounds and `8 of 80` in rounds 3–10 for the old slice) before permanently excluding both attackers by rounds 4–5 (compared with `6 of 200` all rounds and `1 of 160` in rounds 3–10 at 28 px).
9. **Environment Dependence:** Exact bit-identical weight hashes and discrete test-set accuracy (such as seed 42 defended `86.54%`) are reproducible on matching OS, Python/PyTorch/NumPy versions, and CPU thread counts; another environment (Linux, Python 3.13, PyTorch 2.15 CPU) produced `86.86%` for seed 42 defended.
10. **Missing 128 px Stateless-Gate Ablation:** No stateless-gate ablation was run at 128 px.

---

## 14. Detailed CHANGELOG (v1 vs. v2 Report)

| Item / Metric | Prior v1 / Draft Value | Revised v2 Value | Reason for Revision |
|---|---|---|---|
| Sample Size ($n$) | $n = 5$ (Seeds 42–46) | $n = 10$ (Seeds 42–51) | Extended to $n=10$ across all tables for statistical rigor. |
| Defended Acc ($n=10$) | $86.09 \pm 1.24\%$ | **$86.41 \pm 1.08\%$** | Recomputed from complete 10-seed execution. |
| Defended Sens ($n=10$) | $93.74 \pm 2.92\%$ | **$93.80 \pm 2.36\%$** | Recomputed from complete 10-seed execution. |
| Attacked Acc ($n=10$) | $73.72 \pm 4.37\%$ | **$73.01 \pm 3.49\%$** | Recomputed from complete 10-seed execution. |
| Layer Shapes (`fc1.weight`) | `[128, 784]` | **`[64, 1568]` (28px), `[64, 6272]` (128px)** | Corrected from `PneumoniaCNN.named_parameters()`. |
| Layer Shapes (`fc2.weight`) | `[1, 128]` | **`[2, 64]`** | Corrected from `PneumoniaCNN.named_parameters()`. |
| Late-Round Honest Cosine | $0.70 \le \cos \le 0.73$ | **$0.8759 \rightarrow 0.3662$** | Replaced inaccurate narrative with exact values from `drift_diagnostics.json`. |
| Late-Round Attacker Cosine (Sec 8.2 & Changelog) | Earlier text: `+0.18 to +0.36` across late rounds | **Positive in most rounds from round 3: client 3 in 7 of 8 rounds (`-0.0424` to `+0.3015`), client 7 in 6 of 8 (`-0.2513` to `+0.3593`); combined `-0.25` to `+0.36`** | Recomputed directly from `drift_diagnostics.json` (`defended.diagnostics`, rounds 3–10). |
| Code Path Statement | "Orchestrator refactored to runner.py" | **"v2 scripts share runner.py; orchestrator/trainer remain separate"** | Accurately describes software architecture without overclaiming. |
| Stateless Seed 42 Acc | 66.83% (Sens: 49.23%) | **73.72% (Sens: 60.77%)** | Re-run confirmed bit-identical to `ablation_stateless.json`; 66.83% was a draft typo. |
| Stateless Gate Claim | "Completely collapsed" | **"Collapsed in 4 of 10 seeds (40%); stable in 6 seeds"** | Nuanced empirical per-seed breakdown. |
| Attacker Updates Admitted (R3–10, 28 px) | "Neutralized drift entirely" | **Full: 1 of 160 vs Stateless: 64 of 160 (6 of 200 across all 10 rounds)** | Replaced narrative claim with exact counted opportunities from `multiseed_v2.json` and `ablation_stateless.json`. |
| Trimmed Mean at 3 Attackers | Trim 2 only (misspecified) | **Added Trim 3 ($85.37 \pm 2.50\%$); noted mathematical identity to Coordinate Median for $n=8$** | Added correctly specified baseline where $k=3$ matches 3 attackers and clarified non-independence. |
| Holm-Bonferroni Correction | Uncorrected p-values only / per-table only | **Per-table: 13 of 22 sig.; Global: 9 of 22 sig.; family declared in table headers** | Reported both per-table and global Holm families from `stats_holm.json` and named 3 sensitivity tests that differ. |
| 128 px Head Slice Evaluation & Exclusions | Seeds 42, 43 ($n=2$); prior draft claimed full quarantine every round | **Seeds 42–46 ($n=5$); NEW admits 18 of 100 all rounds (8 of 80 R3–10), OLD admits 20 of 100 (8 of 80 R3–10); permanent both-attacker exclusion by R4–R5; 0 honest exclusions** | Recomputed from `resolution128.json` (`raw_runs[*].per_round_logs`). |
| 128 px Full Benchmark ($n=5$) & Attack Type | Defended only ($n=2$); Sec 7.3 previously stated dual attack modalities | **Clean ($88.20\%$), Attacked ($70.68\%$), Defended ($87.79\%$); `label_flip` only** | Verified `run_resolution128_experiments.py` uses `runner.py` default `label_flip` only; added `attack_type` metadata to v2 JSONs. |
| 128 px Stateless-Gate Ablation Ref | Cited nonexistent 128 px ablation JSON file | **Removed nonexistent file ref; documented missing 128 px ablation in Limitations** | Reconciled report and script docstring with actual files in `experiments/v2/`. |
| Environment & Table IV Test Tolerance | Generic PyTorch version string; hard `assert accuracy == 86.54` | **Recorded exact env (`Windows 11`, Python `3.13.3`, PyTorch `2.14.0+cpu`, NumPy `2.2.5`, 4 threads); noted `86.86%` on Linux/PyTorch 2.15 CPU; updated `test_fl.py` to `abs(accuracy - 86.54) <= 0.5`** | Documented cross-platform floating-point/thread dependence while preserving strict same-machine determinism checks. |
| Statistical Comparisons | Prose assertions of superiority | **Paired differences + Wilcoxon signed-rank p-values** | Added statistical significance testing ($p > 0.05$ marked NS). |

---

## 15. Complete Verbatim Pytest Suite Execution Output

```
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.1.1, pluggy-1.6.0
rootdir: D:\AntiFLearning-main\AntiFLearning-main
configfile: pytest.ini
plugins: anyio-4.15.1
collected 35 items

backend\tests\test_api.py ..........                                     [ 28%]
backend\tests\test_blockchain.py ....                                    [ 40%]
backend\tests\test_detector.py .......                                   [ 60%]
backend\tests\test_fl.py ......                                          [ 77%]
backend\tests\test_predict.py ...                                        [ 85%]
backend\tests\test_xai_ood.py .....                                      [100%]

============================== warnings summary ===============================
C:\Users\HARSHITA\AppData\Local\Programs\Python\Python313\Lib\site-packages\fastapi\testclient.py:1
  C:\Users\HARSHITA\AppData\Local\Programs\Python\Python313\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

C:\Users\HARSHITA\AppData\Local\Programs\Python\Python313\Lib\site-packages\starlette\testclient.py:53
  C:\Users\HARSHITA\AppData\Local\Programs\Python\Python313\Lib\site-packages\starlette\testclient.py:53: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 35 passed, 2 warnings in 53.97s =======================
```
