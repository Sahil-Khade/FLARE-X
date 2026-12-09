# FLARE-X — Final Corrected 10-Seed Partition-Enforced Benchmark Report

**Report Date:** December 9, 2026  
**Raw Results JSON:** [`experiments/corrected_partition/multiseed_partition_enforced.json`](multiseed_partition_enforced.json)  
**Runner Script:** [`scripts/run_partition_corrected.py`](../../scripts/run_partition_corrected.py)  
**Execution Status:** **Completed (`30 / 30` scenario runs across `10 / 10` seeds; `0` failed or skipped runs; `19m 12s` wall time)**  
**Scope Disclaimer:** All experiments execute across **8 simulated hospital clients running sequentially on a single CPU host** using the public pediatric `PneumoniaMNIST` dataset. This is a **research and educational prototype**, not a clinically validated diagnostic system or a production hospital deployment.

---

## 1. Objective and Experimental Setup

### Objective
In the earlier `experiments/v2/multiseed_v2_partition.json` evaluation (which varied the Dirichlet partition seed alongside the training seed without enforcing floor retries beyond `max_attempts=100`), **7 out of 10 seeds (`42–51`) silently fell short** of the intended minimum client sample (`>= 200`) or minority-class ratio (`>= 0.18`) constraints. The objective of this benchmark is to execute and validate the **corrected protocol (`enforce_floor=True`)** across all 10 seeds (`42–51`) and all three scenarios (`clean`, `attacked`, `defended`)—**30 independent 10-round federated runs**—without altering model architecture, training logic, defense thresholds, or original `experiments/v2/` artifacts.

### Execution Environment
- **Host Architecture:** Windows 11 (`x86_64`), CPU execution
- **Python & Libraries:** Python `3.12.10`, PyTorch (`torch`), NumPy, scikit-learn, SciPy (`stats.wilcoxon`)
- **Determinism (`backend/app/fl/runner.py`):** Explicit seeding per run across `random`, `numpy.random`, `torch.manual_seed`, `torch.backends.cudnn.deterministic = True`, and `torch.use_deterministic_algorithms(True)`

---

## 2. Dataset and Simulated Client Configuration

- **Dataset:** MedMNIST `PneumoniaMNIST` (`28×28` grayscale pediatric chest radiographs), normalized identically to `[-1, 1]` via `(x / 255.0 - 0.5) / 0.5`.
  - **Training Pool (partitioned across clients):** `4,708` images (`1,214` Normal [25.79%], `3,494` Pneumonia [74.21%]).
  - **Validation Split (evaluated at end of each round):** `524` images.
  - **Held-Out Test Split (evaluated once after Round 10):** `624` images (`234` Normal, `390` Pneumonia; zero leakage into training or defense decisions).
- **Simulated Topology & Model:**
  - `8` simulated hospitals (`H1–H8`, zero-indexed client IDs `0–7`) running sequentially in memory.
  - `PneumoniaCNN(resolution=28)`: 2 convolutional blocks (`16 → 32`) + 2-layer FC classification head (`105,346` total parameters; `100,546` FC head parameters).
  - Local optimizer: `Adam(lr=0.001)`, `batch_size=32`, `local_epochs=1`, class-weighted `CrossEntropyLoss([1.939, 0.674])`.
- **Corrected Non-IID Partitioning (`partition_data(..., enforce_floor=True)`):**
  - Dirichlet heterogeneity parameter `alpha = 2.0`.
  - Sampling retries (`max_attempts = 5,000`) continue deterministically per seed until **every** client simultaneously satisfies `total >= 200`, `normal / total >= 0.18`, and `pneumonia / total >= 0.18`.

### Partition Compliance Verification (`Seeds 42–51`)

| Seed | Partition Seed | Total Train Samples (Sum) | Client Size Range `[min_n, max_n]` | Normal Ratio Range `[min_r0, max_r0]` | Min Pneumonia Ratio (`min_r1`) | Floor Met? (`>=200`, `>=0.18`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `42` | `42` | `4,708` | `[252, 801]` | `[0.1836, 0.3717]` | `0.6283` | **Pass (`True`)** |
| `43` | `43` | `4,708` | `[210, 1212]` | `[0.1952, 0.3883]` | `0.6117` | **Pass (`True`)** |
| `44` | `44` | `4,708` | `[250, 1074]` | `[0.1991, 0.4147]` | `0.5853` | **Pass (`True`)** |
| `45` | `45` | `4,708` | `[209, 967]` | `[0.1908, 0.5163]` | `0.4837` | **Pass (`True`)** |
| `46` | `46` | `4,708` | `[312, 1205]` | `[0.1891, 0.5652]` | `0.4348` | **Pass (`True`)** |
| `47` | `47` | `4,708` | `[285, 1169]` | `[0.1914, 0.5183]` | `0.4817` | **Pass (`True`)** |
| `48` | `48` | `4,708` | `[207, 1449]` | `[0.2020, 0.4444]` | `0.5556` | **Pass (`True`)** |
| `49` | `49` | `4,708` | `[271, 1125]` | `[0.2039, 0.3321]` | `0.6679` | **Pass (`True`)** |
| `50` | `50` | `4,708` | `[261, 1109]` | `[0.1850, 0.5119]` | `0.4881` | **Pass (`True`)** |
| `51` | `51` | `4,708` | `[299, 962]` | `[0.2121, 0.3529]` | `0.6471` | **Pass (`True`)** |

*All 10 seeds (`10/10`) conserve every training sample (`4,708`, zero missing or duplicated indices) and satisfy both compliance thresholds.*

---

## 3. Benchmark Methodology

For each seed `s ∈ {42, 43, ..., 51}`, both the execution RNG seed (`seed = s`) and the Dirichlet partition seed (`partition_seed = s`) vary together (`run_fl_experiment(seed=s, ..., partition_seed=s)`), so weight initialization, stochastic batch ordering, and client data partitions co-vary across seeds. Three 10-round scenarios execute identically through `backend/app/fl/runner.py::run_fl_experiment`:

1. **Federated Aggregation (`FLServer.aggregate`):** Standard sample-weighted `FedAvg`, $w_{t+1} = w_t + \sum_{i \in \mathcal{T}} \frac{n_i}{\sum_{j \in \mathcal{T}} n_j} \Delta w_i$, using accepted updates $\mathcal{T}$ (minimum quorum `>= 3`).
2. **Poisoning Attack (`label_flip`):** Compromised hospitals (`H4` / `cid=3` and `H8` / `cid=7`, representing `2/8 = 25%` of clients) flip local labels (`Normal ↔ Pneumonia`) during training.
3. **FLARE-X Defense (`PoisonDetector`):** Computes coordinate-wise median reference $\Delta w_{\text{med}}$ and blended cosine alignment $S_i = 0.70 \cdot \cos(\Delta w_{i,\text{head}}, \Delta w_{\text{med,head}}) + 0.30 \cdot \cos(\Delta w_i, \Delta w_{\text{med}})$ against exact FC head parameters (`100,546`). Rejects updates with $S_i < -0.10$ (rounds 1–2) or $S_i < 0.00$ (rounds 3+), capped at `3` rejections/round. Trust begins at `100` (`-30` on reject, `+10` on accept up to `100`), permanently quarantining clients once `trust < 50` or `K=2` rejections occur within an `M=3`-round sliding window.

---

## 4. Seeds and Scenario Descriptions

| Scenario | Compromised Clients | Detection Active? | Runs Executed |
|---|---|---|---|
| **Clean Baseline (`clean`)** | None (`[]`) | Disabled (`clean` baseline) | Seeds `42–51` (`10` runs × `10` rounds) |
| **Attacked (`attacked`)** | `cid 3` (`H4`), `cid 7` (`H8`) (`label_flip`) | Disabled (`FedAvg` blindly aggregates all `8` clients) | Seeds `42–51` (`10` runs × `10` rounds) |
| **Defended (`defended`)** | `cid 3` (`H4`), `cid 7` (`H8`) (`label_flip`) | Enabled (`PoisonDetector` + 2-strike quarantine) | Seeds `42–51` (`10` runs × `10` rounds) |

---

## 5. Aggregate Metrics (`n = 10` Seeds, Test Split `N = 624`)

Units are stated explicitly below: **Accuracy, Precision, Pneumonia-Class Sensitivity (Recall), and Specificity** are percentages (`0–100%`), whereas **F1-score, ROC-AUC, and Loss** are scalar proportions/loss values (`0–1` for F1/AUC). All dispersion values report **sample standard deviation (`ddof = 1`)**.

| Metric | Unit | Clean (`Mean ± Std` \| `[Min, Max]`) | Attacked (`Mean ± Std` \| `[Min, Max]`) | Defended (`Mean ± Std` \| `[Min, Max]`) |
|---|---|---|---|---|
| **Accuracy** | `%` | **86.67% ± 0.65%** `[85.74, 87.66]` | 72.44% ± 14.02% `[50.16, 87.18]` | **86.36% ± 0.40%** `[85.90, 87.02]` |
| **Precision** | `%` | 85.82% ± 1.29% `[83.74, 87.53]` | 94.47% ± 1.97% `[90.79, 96.47]` | 85.85% ± 2.71% `[83.01, 92.78]` |
| **Pneumonia Sensitivity / Recall** | `%` | **94.28% ± 1.21%** `[93.08, 96.41]` | **59.87% ± 25.06%** `[21.03, 88.46]` | **93.85% ± 3.28%** `[85.64, 97.69]` |
| **Specificity** | `%` | 73.97% ± 3.05% `[68.80, 77.78]` | 93.38% ± 4.73% `[85.04, 98.72]` | 73.89% ± 6.09% `[66.67, 88.89]` |
| **F1-Score** | `0–1` | **0.8984 ± 0.0043** `[0.8919, 0.9046]` | 0.7004 ± 0.2030 `[0.3453, 0.8961]` | **0.8958 ± 0.0030** `[0.8907, 0.9009]` |
| **ROC-AUC** | `0–1` | 0.9234 ± 0.0033 `[0.9191, 0.9290]` | 0.9033 ± 0.0358 `[0.8353, 0.9320]` | 0.9230 ± 0.0045 `[0.9179, 0.9329]` |
| **Test Loss** | scalar | 0.5656 ± 0.0474 `[0.4862, 0.6202]` | 0.4552 ± 0.0896 `[0.3587, 0.5968]` | 0.5600 ± 0.0585 `[0.4304, 0.6426]` |

*Note: High attacked precision (`94.47%`) and specificity (`93.38%`) are artifacts of severe prediction bias toward the Normal class (`FN = 156.5 / 390` pneumonia cases missed per run on average).*

### Aggregated Test Confusion Matrices (`10` Models × `624` Held-Out Test Images = `6,240` Total Evaluations)

Format: `[[TN, FP], [FN, TP]]` computed on the **same `624` held-out test images** (`234` Normal, `390` Pneumonia) evaluated once by each of the `10` seed-specific models (`6,240` total model-evaluation predictions per scenario, **not** `6,240` distinct test images; similarly, the `2,340` Normal and `3,900` Pneumonia totals represent `10` repeated model evaluations of those same `234` and `390` test images).

| Scenario | Summed Evaluation Counts (`10 × 624` predictions) | Mean Matrix per Seed (`624` images) | Interpretation |
|---|---|---|---|
| **Clean** | `[[1731, 609], [223, 3677]]` | `[[173.1, 60.9], [22.3, 367.7]]` | Misses `22.3` Pneumonia-class test images per run on average |
| **Attacked** | `[[2185, 155], [1565, 2335]]` | `[[218.5, 15.5], [156.5, 233.5]]` | Misses **`156.5`** Pneumonia-class test images per run (~7× clean miss count) |
| **Defended** | `[[1729, 611], [240, 3660]]` | `[[172.9, 61.1], [24.0, 366.0]]` | Nearly identical to Clean (`+1.7` mean FN vs Clean) |

### System-Level Poison Blocking vs. Active Detector Rejection Accounting (`Defended` Scenario)

Evaluated across `10 seeds × 10 rounds × 8 clients = 800` client-round aggregation slots (`200` malicious client-round submissions from `H4`/`H8`, `600` honest client-round submissions). Because `multiseed_partition_enforced.json` logs post-decision `admitted_clients` and `excluded_clients` per round, `PoisonDetector` state transitions (`Rejected` on strike 1, `Excluded` lock on strike 2 within `M=3` rounds, and prior-quarantine `Excluded` thereafter) are reconstructed directly from the round exclusion logs and verified against `detector.py` rules. Note that once a client enters permanent quarantine, subsequent rounds skip it due to prior quarantine (`already_excluded`), so **`164 / 200` (`82.00%`) represents the system-level malicious update blocking rate** (active detector rejections plus persistent-quarantine exclusions), **not** a standalone round-by-round cosine-gate rejection rate:

| Scope | Category | Count | Rate |
|---|---|---:|---:|
| **All Rounds (`R1–R10`, `200` malicious slots)** | **Actively Rejected by Detector** (cosine gate prior to/at quarantine lock) | `40 / 200` | **20.00%** *(40/76 = 52.63% of unquarantined slots)* |
| **All Rounds (`R1–R10`, `200` malicious slots)** | **Excluded Due to Prior Quarantine** (`already_excluded = True`) | `124 / 200` | **62.00%** |
| **All Rounds (`R1–R10`, `200` malicious slots)** | **Total System-Level Malicious Blocked** (`Active + Prior Quarantine`) | `164 / 200` | **82.00%** |
| **All Rounds (`R1–R10`, `200` malicious slots)** | **Malicious Updates Admitted into FedAvg (`FN`)** | `36 / 200` | **18.00%** *(36/76 = 47.37% of unquarantined slots)* |
| **Post-Warmup (`R3–R10`, `160` malicious slots)** | Active Rejected / Prior Quarantined / Admitted | `17` / `124` / `19` | `10.62%` / `77.50%` / `11.88%` *(141/160 = 88.12% blocked)* |
| **All Rounds (`R1–R10`, `600` honest slots)** | Actively Rejected (`FP`) / Prior Quarantined / Admitted (`TN`) | `1` / `0` / `599` | `0.17%` / `0.00%` / `99.83%` |
| **End-of-Run Client Quarantine (`20` attackers)** | Attackers Permanently Quarantined (`<=2`-round strike lock) | `17 / 20` *(18/20 excluded in R10)* | **85.00%** *(90.00% in R10)* |
| **End-of-Run Client Quarantine (`60` honest)** | Honest Clients Permanently Quarantined | `0 / 60` | **0.00%** |

*Clarification on Seed `46` (`honest_clients_wrongly_excluded = [1]`):* In `runner.py`, `honest_clients_wrongly_excluded` logs any honest client excluded in *at least one round*. On Seed `46`, honest client `H2` (`cid=1`, `312` samples, `18.91%` Normal ratio) received a **single-round** rejection in Round `9` only, reducing `trusted_count` to `5` that round, and was cleanly **re-admitted in Round `10`** (`0/60` permanent honest quarantines).

---

## 6. Per-Seed Results

### Performance & Confusion Matrices across All 10 Seeds

| Seed | Attacker Sample Share (`n3 + n7`) | Clean `Acc%` / `Sens%` / `F1` | Attacked `Acc%` / `Sens%` / `F1` | Defended `Acc%` / `Sens%` / `Spec%` / `Prec%` / `F1` | Defended CM `[[TN,FP],[FN,TP]]` |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `42` | `608 + 801` (`29.93%`) | `86.70` / `93.08` / `0.8974` | `62.18` / `41.28` / `0.5771` | `86.06` / `95.64` / `70.09` / `84.20` / `0.8956` | `[[164, 70], [17, 373]]` |
| `43` | `422 + 370` (`16.82%`) | `85.74` / `94.10` / `0.8919` | `86.06` / `84.62` / `0.8835` | `86.06` / `93.85` / `73.08` / `85.31` / `0.8938` | `[[171, 63], [24, 366]]` |
| `44` | `453 + 704` (`24.58%`) | `87.02` / `94.87` / `0.9013` | `81.25` / `74.36` / `0.8321` | `86.38` / `94.87` / `72.22` / `85.06` / `0.8970` | `[[169, 65], [20, 370]]` |
| `45` | `539 + 414` (`20.24%`) | `86.70` / `95.38` / `0.8996` | `79.01` / `70.77` / `0.8082` | `86.70` / `95.13` / `72.65` / `85.29` / `0.8994` | `[[170, 64], [19, 371]]` |
| `46` | `1205 + 559` (`37.47%`) | `87.02` / `93.33` / `0.8999` | `50.16` / `21.03` / `0.3453` | `86.54` / `92.31` / `76.92` / `86.96` / `0.8955` | `[[180, 54], [30, 360]]` |
| `47` | `339 + 409` (`15.89%`) | `86.06` / `96.41` / `0.8963` | `87.18` / `88.46` / `0.8961` | `86.06` / `97.69` / `66.67` / `83.01` / `0.8975` | `[[156, 78], [9, 381]]` |
| `48` | `303 + 329` (`13.42%`) | `87.66` / `93.59` / `0.9046` | `86.54` / `85.38` / `0.8880` | `86.86` / `85.64` / `88.89` / `92.78` / `0.8907` | `[[208, 26], [56, 334]]` |
| `49` | `1125 + 400` (`32.39%`) | `85.90` / `93.08` / `0.8919` | `53.69` / `26.92` / `0.4208` | `86.06` / `92.82` / `74.79` / `85.99` / `0.8927` | `[[175, 59], [28, 362]]` |
| `50` | `611 + 535` (`24.34%`) | `86.38` / `95.64` / `0.8977` | `75.16` / `63.08` / `0.7604` | `85.90` / `96.15` / `68.80` / `83.71` / `0.8950` | `[[161, 73], [15, 375]]` |
| `51` | `510 + 848` (`28.84%`) | `87.50` / `93.33` / `0.9032` | `63.14` / `42.82` / `0.5922` | `87.02` / `94.36` / `74.79` / `86.18` / `0.9009` | `[[175, 59], [22, 368]]` |

### Per-Seed Detection & Quarantine Timeline (`Defended`)

| Seed | `H4` (`cid 3`) Excluded Rounds | `H8` (`cid 7`) Excluded Rounds | Quarantine Lock Rounds (`H4`, `H8`) | Honest Single-Round `FP` |
|:---:|---|---|---|---|
| `42` | `R1–R10` (`10/10`) | `R1–R10` (`10/10`) | `R2`, `R2` | None |
| `43` | `R1–R10` (`10/10`) | `R2, R4–R10` (`8/10`) | `R2`, `R4` | None |
| `44` | `R2–R10` (`9/10`) | `R2–R10` (`9/10`) | `R3`, `R3` | None |
| `45` | `R2–R10` (`9/10`) | `R2–R10` (`9/10`) | `R3`, `R3` | None |
| `46` | `R2–R10` (`9/10`) | `R2–R10` (`9/10`) | `R3`, `R3` | `H2` (`cid 1`) in **`R9` only** |
| `47` | `R3, R10` (`2/10`) | `R1–R10` (`10/10`) | Not quarantined, `R2` | None |
| `48` | `R3, R9` (`2/10`) | `R3, R9` (`2/10`) | Not quarantined, Not quarantined | None |
| `49` | `R2–R10` (`9/10`) | `R2–R10` (`9/10`) | `R3`, `R3` | None |
| `50` | `R2–R10` (`9/10`) | `R2–R10` (`9/10`) | `R3`, `R3` | None |
| `51` | `R1–R10` (`10/10`) | `R1–R10` (`10/10`) | `R2`, `R2` | None |

---

## 7. Scenario Comparisons (`n = 10` Paired Differences, Unadjusted & Holm-Adjusted Wilcoxon Tests)

To control family-wise Type I error across multiple paired comparisons at $\alpha = 0.05$, exact two-sided Wilcoxon signed-rank `p`-values are reported alongside **step-down Holm–Bonferroni adjusted `p`-values** for both the `m = 10` reported table tests (`p_Holm (m=10)`) and the complete `m = 21` metric-pair matrix (`3` scenario pairs × `7` recorded metrics, `p_Holm (m=21)`).

| Comparison | Metric | Mean Paired Diff (`± Std`) | Range `[Min, Max]` | Unadjusted `p` | `p_Holm (m=10)` | `p_Holm (m=21)` |
|---|---|---:|---:|---:|---:|---:|
| **Clean − Attacked** | Accuracy (`%`) | **+14.23 ± 14.09** | `[-1.12, +36.86]` | `0.013672` | `0.070312` | `0.164062` |
| **Clean − Attacked** | Pneumonia Sensitivity (`%`) | **+34.41 ± 24.28** | `[+7.95, +72.30]` | `0.001953` | **`0.019531`** | **`0.041016`** |
| **Clean − Attacked** | F1-Score | **+0.1980 ± 0.2025** | `[+0.0002, +0.5546]` | `0.001953` | **`0.019531`** | **`0.041016`** |
| **Defended − Attacked** | Accuracy (`%`) | **+13.93 ± 14.04** | `[-1.12, +36.38]` | `0.011719` | `0.070312` | `0.152344` |
| **Defended − Attacked** | Pneumonia Sensitivity (`%`) | **+33.97 ± 25.32** | `[+0.26, +71.28]` | `0.001953` | **`0.019531`** | **`0.041016`** |
| **Defended − Attacked** | F1-Score | **+0.1954 ± 0.2030** | `[+0.0014, +0.5502]` | `0.001953` | **`0.019531`** | **`0.041016`** |
| **Defended − Clean** | Accuracy (`%`) | `-0.30 ± 0.39` | `[-0.80, +0.32]` | `0.031250` | `0.125000` | `0.343750` |
| **Defended − Clean** | Pneumonia Sensitivity (`%`) | `-0.44 ± 2.83` | `[-7.95, +2.56]` | `0.800781` | `1.000000` | `1.000000` |
| **Defended − Clean** | F1-Score | `-0.0026 ± 0.0046` | `[-0.0139, +0.0019]` | `0.083984` | `0.251953` | `0.755859` |
| **Defended − Clean** | ROC-AUC | `-0.0004 ± 0.0023` | `[-0.0046, +0.0039]` | `0.593750` | `1.000000` | `1.000000` |

1. **Clean vs. Attacked:** Label-flipping poisoning sharply degrades Pneumonia-class sensitivity on this benchmark across all `10` seeds (unadjusted `p = 0.001953`, `p_Holm = 0.019531` / `0.041016`), peaking at a **−72.30 percentage-point** drop on Seed `46` (`93.33% → 21.03%`). Accuracy differences (`unadjusted p = 0.013672`) do not retain significance after Holm adjustment (`p_Holm = 0.070312`) because Seeds `43, 47, 48` experienced small accuracy shifts.
2. **Defended vs. Attacked:** `PoisonDetector` raises Pneumonia-class sensitivity (`+0.26` to `+71.28` pp) and F1-score on every seed (`p_Holm = 0.019531` [`m=10`], `0.041016` [`m=21`]), lifting worst-case F1 from `0.3453` to `0.8955` and reducing accuracy dispersion (`Std`) from `14.02%` to `0.40%`.
3. **Defended vs. Clean:** Defense preserves baseline benchmark Pneumonia-class sensitivity (`-0.44 pp`, `p_Holm = 1.000`), F1 (`-0.0026`, `p_Holm = 0.252`), ROC-AUC (`-0.0004`, `p_Holm = 1.000`), and overall accuracy (`-0.30 pp`, unadjusted `p = 0.031250`, `p_Holm = 0.125000` — non-significant after multiple-testing correction). Note that Pneumonia-class sensitivity measures retrospective positive-class recall on `PneumoniaMNIST`, not real-world clinical effectiveness.

---

## 8. Interpretation of Findings

1. **Co-Varying Seeds & Empirical Association with Attacker Sample Share:** Both `seed` and `partition_seed` vary together per run (`partition_seed = seed`), so per-seed differences reflect the combined effect of client data splits, initial weights, and SGD batch order. Within that co-varying setup, attacked severity shows a clear empirical association with attacker sample share under sample-weighted `FedAvg` (`n_i / 4708`): in seeds where compromised clients happened to hold smaller shares (`13.42%–16.82%` in Seeds `48, 47, 43`), `Attacked` still retained `84.62%–88.46%` Pneumonia-class sensitivity, whereas in seeds where attackers held `28.8%–37.5%` (Seeds `42, 46, 49, 51`), unmitigated `FedAvg` suffered severe Pneumonia-class sensitivity drops (`21.03%–42.82%`).
2. **Quarantine Succeeds Consistently in High-Impact Runs:** Across all `7` seeds where attackers held `>= 20%` of samples (plus Seed `43`), FLARE-X quarantined both attackers by Round `2`, `3`, or `4`, recovering `92.31%–96.15%` Pneumonia-class sensitivity.
3. **Why False Negatives Occurred on Seeds `47` & `48` (Detector Limit):** On Seed `48`, where compromised clients held `13.42%` of total samples, rejections occurred only twice (`R3` and `R9`—`6` rounds apart, outside the `M=3` persistence window), allowing trust to recover (`100 → 70 → 80 → 90 → 100`) between strikes. Because attacker updates were admitted in `8/10` rounds (`36/200` total malicious admissions across all seeds), Seed `48` defended Pneumonia-class sensitivity (`85.64%`) tracked attacked Pneumonia-class sensitivity (`85.38%`) rather than clean (`93.59%`), even though overall accuracy remained `86.86%` (`0.9329` AUC).
4. **Why Seed `46` Had a Transient Single-Round False Positive (`0.17%`):** Under enforced non-IID heterogeneity, honest client `H2` (`18.91%` Normal samples) experienced transient update drift in Round `9` (`1` out of `600` honest decisions) and was rejected for Round `9` only—demonstrating how the `K=2`-of-`M=3` persistence window avoids permanently banning honest clients over single-round oscillations (`0/60` permanent honest quarantines).
5. **Consistency with V2 Results:** Aggregate corrected-protocol `Defended` accuracy (**86.36% ± 0.40%**) and Pneumonia-class sensitivity (**93.85% ± 3.28%**) align closely with legacy V2 (`multiseed_v2.json` `86.41% ± 1.08%`, `93.80% ± 2.36%` and `multiseed_v2_partition.json` `86.31% ± 1.21%`), confirming that enforcing the partition floor preserves the V2 empirical findings without silent floor violations.

---

## 9. Limitations and Threats to Validity

- **Simulated Single-Host Prototype:** All `8` hospital clients execute sequentially inside one Python process on public pediatric `PneumoniaMNIST` images (`28×28`); latency, asynchronous client dropouts, transport security (`mTLS`), and hospital EHR heterogeneity are not modeled.
- **Not Clinically Validated:** Model metrics—including Pneumonia-class sensitivity on `PneumoniaMNIST`—reflect retrospective benchmark classification performance on the `624`-image test set (evaluated `10` times across seed-specific models, not `6,240` unique patients) and cannot be interpreted as clinical effectiveness, prospective readiness, or regulatory compliance.
- **No Security Guarantee Against All Attacks:** Evaluated strictly under `label_flip` poisoning (`2/8 = 25%` malicious nodes). Sparse/intermittent attackers spacing malicious updates beyond the `M=3`-round persistence window can evade permanent quarantine (observed in Seeds `47` and `48`), adaptive stealth adversaries or targeted backdoors are outside scope, and `>= 50%` Byzantine collusion violates median breakdown assumptions (documented in `experiments/v2/attacker_sweep.json`).
- **Transient False-Positive Sensitivity Trade-Off:** Enforcing strict non-IID heterogeneity occasionally places honest minority-heavy clients near the round cosine boundary (e.g., Seed `46` Round `9`), though 2-strike persistence successfully prevented permanent expulsion.

---

## 10. Reproduction Instructions and Output Files

### Output & Verification Paths
- **Raw Multi-Seed Results JSON (all 30 runs, partition stats, round logs, confusion matrices):** [`experiments/corrected_partition/multiseed_partition_enforced.json`](multiseed_partition_enforced.json)
- **Partition Diagnostic Note:** [`docs/PARTITION_DIAGNOSTIC.md`](../../docs/PARTITION_DIAGNOSTIC.md)
- **Original V2 Benchmark Artifacts (preserved untouched):** `experiments/v2/`

### Reproduction Command (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
python -u scripts\run_partition_corrected.py --run-benchmark
```
*(Expected runtime on CPU: ~19 minutes for `10` seeds × `3` scenarios × `10` rounds. Use `--check-only` for instant partition-floor validation only.)*
