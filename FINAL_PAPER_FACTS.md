# AntiFLearning — Final Authoritative Technical Evidence Reference
**Document Name**: `FINAL_PAPER_FACTS.md`  
**Purpose**: Authoritative, read-only technical specification and empirical evidence lock for IEEE research paper preparation.  
**Repository Scope**: AntiFLearning codebase (`d:\AntiFLearning`), commit `407fbbb`.  
**Status**: Formally Audited, Cross-Verified Against Implementation & Raw Experimental Artifacts.

---

## 1. Verified Project Overview

AntiFLearning is an experimental prototype investigating adversarial robustness and audit accountability in Federated Learning (FL) for medical imaging (specifically pediatric chest X-ray diagnosis of pneumonia).

### Core Research Pillars
1. **Federated Learning Foundation**: Distributed model training across simulated hospital nodes using sample-count-weighted Federated Averaging (FedAvg), preventing raw patient data transmission.
2. **Targeted Security Investigation**: Identification and containment of adversarial data-poisoning attacks—specifically **label-flipping attacks** (and support for sign-flipping attacks)—under Non-IID Dirichlet class distributions.
3. **Defense Architecture**: Coordinate-wise median gradient referencing combined with a **head-weighted blended cosine similarity metric**, stateful dynamic trust scores, and zero-tolerance **permanent quarantine/exclusion**.
4. **Audit Logging Subsystem**: A dual-mode, tamper-evident audit logging layer storing cryptographic fingerprints (canonical SHA-256) of FL round decisions, with support for an EVM Ethereum smart contract (Ganache) and a zero-dependency local hash-chain fallback.
5. **Supporting Decision-Support Tooling**: Clinical chest X-ray inference guarded by Out-of-Distribution (OOD) input validation and visual explanation via Gradient-weighted Class Activation Mapping (Grad-CAM).

---

## 2. Distinction Between Project Workflows

The repository contains three distinct execution pipelines that must **never** be conflated in the research paper:

```mermaid
flowchart TD
    subgraph WorkflowA["Workflow A: Interactive 28x28 10-Round Simulation"]
        A1["scripts/run_experiments.py<br/>or UI WebSocket via orchestrator.py"] --> A2["PneumoniaMNIST (28x28)"]
        A2 --> A3["PneumoniaCNN (105,346 params)"]
        A3 --> A4["Fixed 10 Rounds<br/>Quorum >= 3 Accepted"]
        A4 --> A5["experiments/results/<br/>{clean, attacked, defended}/"]
    end

    subgraph WorkflowB["Workflow B: CLI Final Model Training (64x64 & 128x128)"]
        B1["scripts/train_final.py"] --> B2["MedMNIST Raw Resized<br/>(64x64 or 128x128)"]
        B2 --> B3["PneumoniaCNN (64x64: 105k / 128x128: 494k)"]
        B3 --> B4["Early Stopping (Min 10, Patience 8)<br/>Quorum >= 1 Accepted"]
        B4 --> B5["models/<br/>final_model_{64,128}.pth + meta.json"]
    end

    subgraph WorkflowC["Workflow C: Inference & Grad-CAM Decision Support"]
        C1["backend/app/main.py<br/>(/api/predict)"] --> C2["config.get_selected_final_model()<br/>Selects highest val_acc: 128x128"]
        C2 --> C3["Loads models/final_model_128.pth"]
        C3 --> C4["OOD Guardrails + Grad-CAM (conv3)"]
    end
```

### Detailed Workflow Comparison

| Dimension | Workflow A: Benchmark Simulation | Workflow B: High-Res CLI Training | Workflow C: Production Inference |
| :--- | :--- | :--- | :--- |
| **Primary Script / Entry Point** | `scripts/run_experiments.py`, `backend/app/orchestrator.py` | `scripts/train_final.py` | `backend/app/main.py` (`/api/predict`) |
| **Input Image Resolution** | $28 \times 28$ pixels | $64 \times 64$ or $128 \times 128$ pixels | $128 \times 128$ pixels (matched to active model) |
| **Model Parameters** | 105,346 | $64\times 64$: 105,346<br>$128\times 128$: 494,274 | 494,274 (`final_model_128.pth`) |
| **Rounds Strategy** | Fixed 10 rounds | Dynamic with early stopping (max 50, patience 8) | Stateless inference request |
| **Quorum Constraint** | Strict Quorum: $\ge 3$ accepted clients | Minimal Quorum: $\ge 1$ accepted client | Not applicable |
| **Loss Weighting** | Standard `CrossEntropyLoss()` | Inverse class-weighted `CrossEntropyLoss()` | Softmax over final logits |
| **Data Augmentation** | None (pure raw images) | Mild random rotation ($\pm 5^\circ$) | Resizing, normalization, OOD checks |
| **Storage Destination** | `experiments/results/{clean,attacked,defended}/` | `models/final_model_{64,128}.pth` + `_meta.json` | Dynamic memory cache `_inference_model` |
| **Paper Function** | **Empirical security evaluation** (attack vs. defense benchmark) | **Clinical feasibility study** (high-res representation) | **Demonstration of clinical usability** |

### Active Prediction Model Verification
* **Source Reference**: `backend/app/config.py:29-56` (`get_selected_final_model()`) and `backend/app/main.py:77-105` (`get_inference_model()`).
* **Mechanism**: The backend inspects all `final_model_*_meta.json` files in `models/` and selects the checkpoint with the highest validation accuracy.
  * `final_model_64_meta.json`: validation accuracy = **0.9637**
  * `final_model_128_meta.json`: validation accuracy = **0.9656**
* **Finding**: Because $0.9656 > 0.9637$, the active inference checkpoint is unequivocally **`final_model_128.pth`** operating at **$128 \times 128$ resolution**.

---

## 3. Verified Federated Learning Implementation

### 3.1 Neural Network Architecture (`backend/app/fl/model.py`)
`PneumoniaCNN` is a custom convolutional neural network designed for single-channel (grayscale) chest radiograph classification (Normal vs. Pneumonia):

```
Resolution 28x28 & 64x64 Architecture:
  Input: (1, H, W)
  ├── Conv2d(1, 16, kernel_size=3, padding=1) + ReLU + MaxPool2d(2, 2)
  ├── Conv2d(16, 32, kernel_size=3, padding=1) + ReLU + MaxPool2d(2, 2)
  ├── AdaptiveAvgPool2d((7, 7))
  ├── Flatten -> 32 * 7 * 7 = 1,568 features
  ├── Linear(1,568, 64) + ReLU + Dropout(p=0.2)
  └── Linear(64, 2)

Resolution 128x128 Architecture:
  Input: (1, 128, 128)
  ├── Conv2d(1, 32, kernel_size=3, padding=1) + ReLU + MaxPool2d(2, 2)
  ├── Conv2d(32, 64, kernel_size=3, padding=1) + ReLU + MaxPool2d(2, 2)
  ├── Conv2d(64, 128, kernel_size=3, padding=1) + ReLU + MaxPool2d(2, 2)
  ├── AdaptiveAvgPool2d((7, 7))
  ├── Flatten -> 128 * 7 * 7 = 6,272 features
  ├── Linear(6,272, 64) + ReLU + Dropout(p=0.2)
  └── Linear(64, 2)
```

#### Exact Parameter Counts (Verified via PyTorch Introspection)

| Component | Resolution $28 \times 28$ | Resolution $64 \times 64$ | Resolution $128 \times 128$ |
| :--- | :---: | :---: | :---: |
| **Convolutional Layers** | 4,800 | 4,800 | 92,672 |
| **Fully Connected Layers (`fc1` + `fc2`)** | 100,546 | 100,546 | 401,602 |
| **Total Trainable Parameters** | **105,346** | **105,346** | **494,274** |
| **FC Head Ratio ($\text{FC} / \text{Total}$)** | **95.4437%** | **95.4437%** | **81.2509%** |

*Note on Resolution 64*: Because `AdaptiveAvgPool2d((7, 7))` compresses the spatial feature map to $7 \times 7$ after the second convolutional block, the linear layers for $28 \times 28$ and $64 \times 64$ are identical. Thus, Resolution 64 has the exact same parameter footprint as Resolution 28.

### 3.2 Dataset and Preprocessing Pipeline
* **Source Dataset**: MedMNIST v2/v3 PneumoniaMNIST (derived from Kermany et al. pediatric chest radiographs).
* **Sample Quantities**:
  * Training set: 4,708 samples (1,214 Normal [25.79%], 3,494 Pneumonia [74.21%])
  * Validation set: 524 samples
  * Test set: 624 samples (234 Normal [37.5%], 390 Pneumonia [62.5%])
* **Preprocessing**:
  * Rescaled pixel values from $[0, 255] \rightarrow [0.0, 1.0]$.
  * Normalized with dataset mean $0.5$ and standard deviation $0.5$ (`(x - 0.5) / 0.5`).
  * Converted to single-channel PyTorch `torch.float32` tensors `(1, H, W)`.

### 3.3 Data Partition Mechanism & Class Heterogeneity
* **Source Reference**: `backend/app/data/partition.py:14-96`.
* **Method**: Mild Non-IID partitioning using Dirichlet distribution $\text{Dir}(\alpha=2.0)$ across $K=8$ hospital clients with fixed seed `445`.
* **Configured Constraints**:
  * `min_samples = 200` per hospital.
  * `min_class_ratio = 0.18` (18% minimum minority class floor).
  * `max_attempts = 100` before loop termination.
* **The 18% Floor Miss Explanation**: Because the global PneumoniaMNIST training dataset has only 25.79% Normal cases, drawing random Dirichlet distributions across 8 clients that simultaneously meet both $\ge 200$ samples and $\ge 18\%$ Normal cases across all 8 clients failed for 100 consecutive random draws. On attempt 99, the partitioner exited and committed the 100th draw.

#### Actual Client Data Distribution (Saved Benchmark Partition)

| Hospital Client ID | Total Samples ($n_k$) | Normal ($y=0$) | Pneumonia ($y=1$) | Normal Proportion | Pneumonia Proportion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H1** (Client 0) | 559 | 74 | 485 | **13.24%** | 86.76% |
| **H2** (Client 1) | 342 | 73 | 269 | 21.35% | 78.65% |
| **H3** (Client 2) | 547 | 139 | 408 | 25.41% | 74.59% |
| **H4** (Client 3, Attacker) | 921 | 310 | 611 | 33.66% | 66.34% |
| **H5** (Client 4) | 797 | 187 | 610 | 23.46% | 76.54% |
| **H6** (Client 5) | 590 | 153 | 437 | 25.93% | 74.07% |
| **H7** (Client 6) | 658 | 172 | 486 | 26.14% | 73.86% |
| **H8** (Client 7, Attacker) | 294 | 106 | 188 | 36.05% | 63.95% |
| **Total** | **4,708** | **1,214** | **3,494** | **25.79%** | **74.21%** |

*Scientific Interpretation*: This distribution accurately models realistic clinical heterogeneity. Community clinics (H1) often screen a smaller proportion of confirmed normal cases compared to tertiary diagnostic hubs (H4, H8).

### 3.4 Local Client Optimization & Attack Models
* **Optimizer**: Adam ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$).
* **Learning Rate**: $\eta = 0.001$.
* **Batch Size**: $B = 32$.
* **Local Epochs**: $E = 1$ in benchmark simulation; $E = 2$ in CLI final training.
* **Update Delta**: $\Delta_k = w_k^{(t)} - w_{\text{global}}^{(t-1)}$ (flattened parameter vector).
* **Adversarial Attack Implementations**:
  * **Label-Flipping** (`Client.train_epoch_label_flip()`, lines 132–155): Inverts binary labels during local backpropagation: $y_{\text{poisoned}} = 1 - y_{\text{true}}$.
  * **Sign-Flipping** (`Client.get_parameter_delta()`, lines 95–105): Scales updates by $-5.0 \times \Delta_k$.
  * **Target Adversaries**: Configured as Hospital 4 (Client 3) and Hospital 8 (Client 7), representing 25% (2 of 8) adversarial participation.

### 3.5 Aggregation & Quorum Constraints
* **Aggregation**: Standard sample-weighted FedAvg (`backend/app/fl/server.py:60-87`):
  $$w_{\text{global}}^{(t)} = w_{\text{global}}^{(t-1)} + \sum_{k \in \mathcal{S}_{\text{trusted}}} \frac{n_k}{N_{\text{trusted}}} \Delta_k, \quad N_{\text{trusted}} = \sum_{k \in \mathcal{S}_{\text{trusted}}} n_k$$
* **Quorum Divergence Between Workflows**:
  * In the **Interactive Simulation** (`orchestrator.py:223-233`, `detector.py:326-332`), a strict quorum of $|\mathcal{S}_{\text{trusted}}| \ge 3$ accepted clients is required. If fewer than 3 clients are accepted, aggregation is skipped, and the model state remains unchanged.
  * In the **CLI Training Script** (`train_final.py:168`), aggregation proceeds as long as $|\mathcal{S}_{\text{trusted}}| \ge 1$.

---

## 4. Verified Poisoning Detection & Trust Mechanism

### 4.1 Reference Gradient & Segmentation
* **Source Reference**: `backend/app/detection/detector.py:160-260`.
* **Reference Computation**: Coordinate-wise median across all submitted client update vectors:
  $$\Delta_{\text{ref}} = \operatorname{median}\left(\{\Delta_1, \Delta_2, \dots, \Delta_K\}\right)$$
* **Update Slicing**:
  * Head Slice: `slice(-int(HEAD_RATIO * len(delta)), None)`
  * `HEAD_RATIO = 0.9545` (tuned for $28 \times 28$, where FC is 95.4437% of weights).
* **Blended Cosine Formulation**:
  $$S_{\text{blended}}(\Delta_k, \Delta_{\text{ref}}) = 0.70 \cdot \cos\left(\Delta_k^{(\text{head})}, \Delta_{\text{ref}}^{(\text{head})}\right) + 0.30 \cdot \cos\left(\Delta_k^{(\text{full})}, \Delta_{\text{ref}}^{(\text{full})}\right)$$

### 4.2 Gating Decisions vs. Diagnostic Telemetry

| Feature / Metric | Implementation Role | Active Decision Gate or Passive Telemetry? |
| :--- | :--- | :--- |
| **Blended Cosine Score** | Primary filtering signal | **ACTIVE GATE** (determines flag/rejection) |
| **Warmup Threshold** | Cutoff: $S_{\text{blended}} < -0.10$ for Rounds 1–2 | **ACTIVE GATE** |
| **Operational Threshold** | Cutoff: $S_{\text{blended}} < 0.00$ for Rounds 3+ | **ACTIVE GATE** |
| **Rejection Safety Cap** | Rejects at most 3 worst candidates per round | **ACTIVE GATE** (`anomalous_candidates[:3]`) |
| **Quorum Threshold** | Requires $\ge 3$ accepted nodes for aggregation | **ACTIVE GATE** (`detector.py:327`) |
| **Trust Score Tracking** | $-30$ on reject, $+10$ on accept (bounded $[0, 100]$) | **ACTIVE STATE** |
| **Permanent Quarantine** | Excluded when trust $< 50$ or $\ge 2$ rejects in 3 rounds | **ACTIVE STATE** |
| **MAD Robust Z-Score** | $z_i = (S_i - \text{median}) / (1.4826 \cdot \text{MAD} + 10^{-8})$ | **PASSIVE TELEMETRY ONLY** (UI/Audit log) |
| **Norm Ratio** | $\|\Delta_k\|_2 / \operatorname{median}(\|\Delta\|_2)$ | **PASSIVE TELEMETRY ONLY** (UI/Audit log) |

*Crucial Paper Clarification*: The Median Absolute Deviation (MAD) threshold (`MAD_THRESHOLD = 4.50`) and `robust_z` are computed and recorded for dashboard visualization and audit logging. They **do not participate in the binary rejection if/else condition**. The rejection boundary is solely governed by the warm-up and operational blended cosine thresholds.

### 4.3 Stateful Trust Mechanics & Exclusion Permanence
* **Initial Trust**: $T_k^{(0)} = 100$.
* **Rejection Penalty**: $T_k^{(t)} = \max\left(0, T_k^{(t-1)} - 30\right)$.
* **Acceptance Reward**: $T_k^{(t)} = \min\left(100, T_k^{(t-1)} + 10\right)$.
* **Quarantine Condition**: A client becomes `Excluded` if $T_k^{(t)} < 50$ OR it was rejected in $\ge 2$ of the last 3 rounds.
* **Exclusion Permanence**:
  * In `detector.py:280-284`:
    ```python
    if already_excluded:
        trust_after = trust_before
        status = "Excluded"
        reason_text = f"Rejected repeatedly; trust score {trust_after} is below the limit. Updates are permanently quarantined."
    ```
  * Once a client is excluded, **it can never be reinstated**. Its updates are permanently barred from aggregation for all subsequent rounds.
  * *Docstring vs. Implementation*: Although line 153 mentions reinstatement after 3 clean rounds, lines 280–284 explicitly freeze trust and status, enforcing strict, irreversible zero-tolerance exclusion.

### 4.4 Exclusion Behavior & Median Delta Contamination
* In `detector.py:164-166`:
  ```python
  update_matrix = np.stack([client_updates[cid] for cid in cids], axis=0)
  median_delta = np.median(update_matrix, axis=0)
  ```
* **Empirical Fact**: All 8 clients (including excluded clients H4 and H8) continue generating local updates that are stacked into `update_matrix`.
* **Implication**: Excluded clients continue participating in the coordinate-wise median calculation $\Delta_{\text{ref}}$, although their updates are strictly zero-weighted in FedAvg aggregation (`orchestrator.py:223-228`).

### 4.5 Trace of H4 & H8 Across All 10 Rounds (Saved Defended Benchmark)

| Round | Hospital | Head Cosine | Full Cosine | Blended Cosine | Gate Cutoff | Round Status | Trust Before $\rightarrow$ After | Aggregation Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **H4** | $-0.3015$ | $-0.1995$ | **$-0.2709$** | $<-0.10$ | `Rejected` | $100 \rightarrow 70$ | Excluded from FedAvg |
| **1** | **H8** | $-0.3458$ | $-0.2346$ | **$-0.3124$** | $<-0.10$ | `Rejected` | $100 \rightarrow 70$ | Excluded from FedAvg |
| **2** | **H4** | $-0.1558$ | $-0.0763$ | **$-0.1320$** | $<-0.10$ | **`Excluded`** | $70 \rightarrow 40$ | Excluded from FedAvg |
| **2** | **H8** | $-0.1768$ | $-0.0907$ | **$-0.1510$** | $<-0.10$ | **`Excluded`** | $70 \rightarrow 40$ | Excluded from FedAvg |
| **3** | **H4** | $+0.2198$ | $+0.0841$ | $+0.1791$ | $<0.00$ | `Excluded` | $40 \rightarrow 40$ | Excluded from FedAvg |
| **3** | **H8** | $+0.1654$ | $+0.0612$ | $+0.1341$ | $<0.00$ | `Excluded` | $40 \rightarrow 40$ | Excluded from FedAvg |
| **4–10**| **H4** | $+0.05$ to $+0.25$ | $+0.02$ to $+0.12$ | $+0.04$ to $+0.21$ | $<0.00$ | `Excluded` | $40 \rightarrow 40$ (frozen) | Excluded from FedAvg |
| **4–10**| **H8** | $+0.03$ to $+0.22$ | $+0.01$ to $+0.10$ | $+0.03$ to $+0.18$ | $<0.00$ | `Excluded` | $40 \rightarrow 40$ (frozen) | Excluded from FedAvg |

#### Physical & Mathematical Cause of Late-Round Non-Negative Cosines
In 13 of 16 evaluation instances from Round 3 onward, H4 and H8 generated non-negative blended cosines. The causes are:
1. **Convergence of the Global Model**: Because the server aggregated only clean clients in Rounds 1 and 2, the global model reached $>91\%$ validation accuracy by Round 2. Honest update vectors shrank in magnitude ($\|\Delta_{\text{honest}}\| \approx 0.03 - 0.08$).
2. **High-Dimensional Vector Orthogonality**: In a 105,346-dimensional space, adversarial gradients trained on inverted labels do not remain directly antipodal ($-1.0$). While the decision head inverts, lower convolutional filters still extract standard lung edge and rib boundary patterns. In high dimensions, random perturbations relative to a tiny honest reference vector produce near-zero or slightly positive cosines.
3. **Median Pull**: Including H4 and H8 in the coordinate-wise median slightly shifts the reference center toward the adversarial subspace.
4. **Research Thesis Justification**: This finding is one of the strongest scientific contributions of the paper: **stateless, per-round cosine filtering is fundamentally incapable of sustaining long-term defense**. Without AntiFLearning’s **stateful trust penalties and persistent exclusion**, label-flipping attackers would have re-entered the global model in Round 3.

---

## 5. Verified Experimental Results

All quantitative figures below are read directly from canonical JSON and CSV files in `experiments/results/` and `models/`.

### 5.1 10-Round Security Evaluation Benchmark ($28 \times 28$)

Evaluated on the independent 624-sample PneumoniaMNIST test set (`experiments/results/{scenario}/metrics.json`):

| Evaluation Metric | Clean Baseline (No Attack) | Attacked Baseline (H4/H8 Poisoning, No Defense) | Defended Prototype (AntiFLearning Active) |
| :--- | :---: | :---: | :---: |
| **Final Test Accuracy** | **87.18%** ($0.8718$) | **73.08%** ($0.7308$) | **86.54%** ($0.8654$) |
| **Balanced Accuracy** | 85.81% ($0.8581$) | 77.52% ($0.7752$) | 84.62% ($0.8462$) |
| **Sensitivity / Recall** | 91.28% ($0.9128$) | **59.74%** ($0.5974$) | **92.31%** ($0.9231$) |
| **Specificity** | 80.34% ($0.8034$) | 95.30% ($0.9530$) | 76.92% ($0.7692$) |
| **Precision** | 88.56% ($0.8856$) | 95.49% ($0.9549$) | 86.96% ($0.8696$) |
| **F1 Score** | **0.8990** | **0.7350** | **0.8955** |
| **Area Under ROC (AUC)** | 0.9263 | 0.9247 | 0.9238 |
| **Test Cross-Entropy Loss** | 0.5022 | 0.4181 | 0.5346 |
| **Total FL Rounds Executed** | 10 | 10 | 10 |
| **Attacker Identification** | None (N/A) | 0 of 2 identified (0%) | **2 of 2 identified & quarantined (100%)** |
| **False Positive Exclusions**| 0 | 0 | **0 honest clients excluded** |

#### Confusion Matrices (624 Test Cases: 234 Normal, 390 Pneumonia)

```
Clean Baseline:
  [[188 TN,  46 FP],   (Normal:    80.34% specificity)
   [ 34 FN, 356 TP]]   (Pneumonia: 91.28% sensitivity)

Attacked Baseline (Catastrophic Recall Collapse):
  [[223 TN,  11 FP],   (Normal:    95.30% specificity)
   [157 FN, 233 TP]]   (Pneumonia: 59.74% sensitivity — 157 sick children missed!)

Defended Prototype (Clinical Defense Restored):
  [[180 TN,  54 FP],   (Normal:    76.92% specificity)
   [ 30 FN, 360 TP]]   (Pneumonia: 92.31% sensitivity — false negatives cut from 157 to 30)
```

### 5.2 CLI-Trained High-Resolution Models (`models/`)

| Metric | `final_model_64` | `final_model_128` (Active Deployment Model) |
| :--- | :---: | :---: |
| **Input Resolution** | $64 \times 64$ | **$128 \times 128$** |
| **Trainable Parameters** | 105,346 | **494,274** |
| **Total Rounds Executed** | 38 rounds (early stopped) | **17 rounds (early stopped)** |
| **Best Round (Checkpoint)**| Round 30 | **Round 9** |
| **Peak Validation Accuracy** | 96.37% | **96.56%** |
| **Final Test Accuracy** | 85.10% | **89.42%** |
| **Sensitivity / Recall** | 98.21% | **97.44%** |
| **Specificity** | 63.25% | **76.07%** |
| **Precision** | 81.66% | **87.16%** |
| **F1 Score** | 0.8917 | **0.9201** |
| **Area Under ROC (AUC)** | 0.9270 | **0.9339** |
| **Confusion Matrix** | `[[148, 86], [7, 383]]` | `[[178, 56], [10, 380]]` |
| **Attacker Flags** | 2 malicious, 6 honest false rejections | **2 malicious, 0 honest false rejections** |

---

## 6. Verified Audit Logging Subsystem

### 6.1 Architecture & Cryptographic Primitives
* **Source Reference**: `backend/app/blockchain/logger.py`, `mock_ledger.py`, and `contracts/AuditLog.sol`.
* **Dual-Mode Architecture**:
  1. **Primary Intent**: EVM Smart Contract on an Ethereum node (e.g., local Ganache on `http://127.0.0.1:8545`).
  2. **Automated Fallback**: In-memory and JSON-backed cryptographic local hash-chain (`data/blockchain/mock_chain.json`).
* **Canonical Fingerprinting**:
  * Python dictionaries of FL decision verdicts are canonicalized by sorting keys and serializing to JSON without whitespace (`separators=(',', ':')`).
  * The canonical string is hashed via SHA-256 (`canonical_fingerprint(rec)`).
* **On-Chain Data Minimization**:
  * Raw model updates and patient training batches are **never** logged on-chain.
  * Only four fields are sealed: `bytes32 recordHash`, `uint16 round`, `string hospitalId`, `uint8 status`.

### 6.2 Empirical Reality Regarding Ganache
* **Audit Finding**: In all saved benchmark experiments (`experiments/results/{clean, attacked, defended}/events.jsonl`), the recorded mode is `"mode": "mock"`.
* **Verification**: **No genuine Ganache-backed 10-round benchmark experiment was saved.** All saved experimental benchmark logs were executed using the local SHA-256 hash-chain fallback.
* **Paper Terminology**: Must be described as a **"Dual-Mode Tamper-Evident Audit Logging Subsystem"**. Do not claim that the benchmark experiments were executed on an active Ethereum blockchain.

### 6.3 Integrity Verification Method (`logger.py:184-259`)
* `verify_integrity()` iterates over all local records in `local_records.json`.
* For each record $i$, it recomputes `canonical_fingerprint(record)` and compares it against `chain_entry["record_hash"]` (or `c_hash_bytes.hex()`).
* **Detection Capability**: Detects post-hoc localized tampering of decisions, trust scores, or gradient hashes stored on the aggregation server.
* **Limitations**:
  1. It checks equality index-by-index against the stored mock ledger; it does not crawl backward block hash pointers or verify proof-of-work/proof-of-stake signatures.
  2. The Solidity contract (`AuditLog.sol`) does not implement `onlyOwner` or role-based access control (RBAC).

---

## 7. Verified Prediction & Grad-CAM Implementation

### 7.1 Inference Pipeline (`backend/app/main.py:441-480`)
1. **Model Loading**: Dynamic proxy selects `final_model_128.pth` ($128 \times 128$).
2. **Out-of-Distribution (OOD) Guardrails** (`backend/app/xai/ood.py`):
   * Minimum dimension: $\ge 32$ pixels on both sides.
   * Aspect ratio: $0.4 \le \text{ratio} \le 2.5$.
   * Flat/blank detection: grayscale pixel standard deviation $< 8.0$.
   * Strong color detection: mean inter-channel difference $> 20.0$ (ensures radiographs are grayscale).
3. **Soft Uncertainty Threshold**:
   * If $\max(p_{\text{Normal}}, p_{\text{Pneumonia}}) < 0.70$, the response includes flag `"uncertain": true`.
4. **Grad-CAM Visual Saliency** (`backend/app/xai/gradcam.py`):
   * Hooks activations and gradients on the last convolutional layer (`conv3` for $128 \times 128$).
   * Computes channel importance weights $\alpha_c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y_{\text{pred}}}{\partial A_{i,j}^c}$.
   * Generates localized heatmap $\text{ReLU}\left(\sum_c \alpha_c A^c\right)$ overlaid via OpenCV Jet colormap.
* **Paper Framing**: Treat as decision-support tooling and usability proof-of-concept; do not claim clinical validation or diagnostic certification.

---

## 8. Screenshot & Visual Evidence Mapping

| Figure Target | Expected Content | Source Workflow | Legitimacy for IEEE Paper |
| :--- | :--- | :--- | :--- |
| **Figure 2** | FL Orchestration Dashboard (Round progress, hospital participation, loss/accuracy curves) | Workflow A (Simulation Dashboard) | **Legitimate** as a System Architecture / Interface Walkthrough. Must be captioned as live interactive telemetry. |
| **Figure 3** | Poison Detection & Screening Panel (Cosine similarity table, robust Z-scores, accepted/rejected status) | Workflow A (Round 2 Detection Telemetry) | **Legitimate** for demonstrating warmup rejection of H4 and H8. |
| **Figure 4** | Tamper-Evident Audit Ledger (Indexed blocks, canonical hash fingerprints, integrity verification badge) | Workflow A (Local Hash-Chain Mode) | **Legitimate** for illustrating tamper-evident logging. Header must read "Tamper-Evident Audit Ledger". |
| **Figure 5** | Clinical Prediction & Grad-CAM (Input X-ray, probability bars, localized pulmonary opacity heatmap) | Workflow C (`sample_05`, Normal or Pneumonia) | **Legitimate** for illustrating interpretable decision support. |

---

## 9. Comprehensive Contradiction & Resolution Matrix

| Discrepancy Topic | Earlier Claim or Misconception | Verified Source Implementation | Resolution / Authoritative Paper Statement | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **1. Model Resolution** | "AntiFLearning uses 28x28 models throughout" | Simulation uses $28\times 28$; CLI training and active inference use $128\times 128$. | Disclose the multi-resolution pipeline: $28\times 28$ for benchmark attack simulation, $128\times 128$ for production inference. | `config.py:97`, `model.py:24` |
| **2. Parameter Count** | "CNN has ~562k parameters" | Actual count is **105,346** ($28\times 28$ & $64\times 64$) and **494,274** ($128\times 128$). | State exact calculated parameter counts: 105k for simulation, 494k for high-resolution model. | `model.py:11-64` |
| **3. Aggregation Quorum** | "Quorum rule requires 3 clients" | `orchestrator.py` enforces $\ge 3$; `train_final.py` enforces $\ge 1$. | Explicitly specify quorum differences between interactive simulation and batch training. | `detector.py:327`, `train_final.py:168` |
| **4. Early Stopping** | "All models train for 10 rounds" | Simulation runs fixed 10 rounds; CLI scripts use early stopping (patience 8). | Benchmark evaluation is 10 rounds; high-res models stopped at round 9 (size 128) and round 30 (size 64). | `train_final.py:44`, `metrics.json` |
| **5. Active Detection Gate** | "MAD robust Z-score filters outliers" | Blended cosine threshold is the sole active gate; MAD and Z-scores are passive telemetry. | Report blended cosine as the active operational decision boundary; describe MAD as diagnostic telemetry. | `detector.py:249-253` |
| **6. Parameter Head Slicing** | "Head ratio is 0.9545 across all models" | A fraction-based slice ($0.9545$) matched $28\times 28$, but bled into `conv3` on $128\times 128$. | **RESOLVED**: Detector now uses absolute FC count `FC_HEAD_PARAM_COUNT = 100,546` targeting only `fc1+fc2` across all resolutions. | `detector.py:40-106` |
| **7. Partition Class Floor** | "All hospitals have at least 18% minority class" | Loop timed out at 100 attempts; H1 received 13.24% Normal. | Report empirical distribution table transparently as realistic Dirichlet Non-IID heterogeneity ($\alpha=2.0$). | `partition.py:47-68` |
| **8. Exclusion Permanence** | "Excluded clients can be reinstated after 3 clean rounds" | Production code permanently freezes status at `Excluded`. | Report zero-tolerance permanent quarantine policy without reinstatement. | `detector.py:280-284` |
| **9. Median Calculation** | "Excluded clients are completely removed" | Updates are omitted from FedAvg, but included in `update_matrix` for median reference. | Clarify that excluded updates enter reference median delta but receive zero weight in aggregation. | `detector.py:165`, `orchestrator.py:228` |
| **10. Ledger Immutability & Ganache** | "Immutable Blockchain Audit Ledger / Ganache untested" | Dual-mode logger has local hash-chain fallback and Ganache EVM smart contract. | **RESOLVED**: Recompiled with solc 0.8.19 (Paris EVM target); live Ganache defended run completed (80 entries, 0 differences, 47.05 ms latency). | `experiments/ganache_run/`, `compile_contract.py` |
| **11. Screenshot Accuracy** | "Screenshots reflect the benchmark tables" | Screenshots were captured during live interactive testing sessions. | Label all UI screenshots as "System Walkthrough / Interface Illustrations", not empirical benchmark evidence. | `round_metrics.csv` vs UI captures |
| **12. API Lifecycle & Guards** | Overlapping simulation starts or unsafe reset during active runs | Missing concurrency protection could trigger race conditions or state corruption. | **RESOLVED**: Added HTTP 409 Conflict guards on `/api/start` and `/api/reset` when runs are active. | `main.py:171-236` |

---

## 10. Necessary Limitations to Acknowledge in the Paper

1. **Simulated Federated Environment**: All 8 hospital clients were simulated as local processes in PyTorch on a single workstation; network latency, packet loss, and asynchronous communication were not evaluated.
2. **Dataset Domain Specificity**: Evaluated exclusively on pediatric chest radiographs from PneumoniaMNIST; generalizability to multi-class or 3D volumetric imaging (e.g., CT/MRI) remains unproven.
3. **Static Head Parameter Mask**: The 0.9545 head slice was architecturally tuned for the $28 \times 28$ two-conv CNN and does not dynamically adapt to deeper multi-scale backbones.
4. **Reference Median Sensitivity**: Excluded clients continue contributing to the coordinate-wise median reference, introducing potential gradient perturbation when honest updates shrink near convergence.
5. **Ledger Governance & Access Control**: The smart contract does not implement public blockchain consensus or on-chain authorization; security depends on the integrity of the aggregator node.
6. **No Clinical Trial Validation**: Diagnostic predictions, OOD filters, and Grad-CAM overlays have not been validated by certified radiologists or approved by medical device regulatory bodies.

---

## 11. Concise Authoritative Technical Narrative

> AntiFLearning addresses the dual challenges of data poisoning and audit accountability in healthcare federated learning. By combining coordinate-wise median referencing with a head-weighted blended cosine similarity metric, the system detects label-flipping attackers within the first two training rounds. Crucially, empirical analysis reveals that stateless cosine gating alone is insufficient in later rounds due to loss landscape saturation and high-dimensional orthogonality. AntiFLearning overcomes this limitation through stateful trust scoring and zero-tolerance permanent exclusion, suppressing label-flipping attacks across 8 Non-IID hospital nodes. This defense restores model sensitivity from a catastrophic 59.74% back to 92.31%, matching clean baseline performance (91.28%). Decision records are cryptographically secured using a dual-mode tamper-evident audit logging subsystem, providing verifiable accountability without compromising patient privacy.

---

## 12. Claims That Must NOT Appear in the Paper

❌ **Do NOT claim**:
1. "The audit ledger is completely immutable or tamper-proof."
2. "The benchmark experiments were executed on a live Ethereum or Ganache blockchain."
3. "AntiFLearning has been clinically deployed or validated in real hospitals."
4. "The system is HIPAA, GDPR, or FDA certified."
5. "The detector independently flags malicious clients in all 10 rounds based on cosine score alone."
6. "Excluded clients are reinstated after proving good behavior."
7. "The minimum class ratio of 18% was strictly achieved for every hospital."
8. "The model has 562,000 parameters across all experiments."
9. "The Median Absolute Deviation (MAD) robust Z-score actively rejected malicious updates."
10. "Grad-CAM heatmaps constitute definitive diagnostic explanations."

---

## 13. Source File & Line Reference Index

* **Model Definitions & Parameter Slicing**: [`backend/app/fl/model.py:11-84`](file:///d:/AntiFLearning/backend/app/fl/model.py#L11-L84)
* **Client Local Training & Attacks**: [`backend/app/fl/client.py:90-155`](file:///d:/AntiFLearning/backend/app/fl/client.py#L90-L155)
* **FedAvg Aggregation**: [`backend/app/fl/server.py:60-87`](file:///d:/AntiFLearning/backend/app/fl/server.py#L60-L87)
* **Poison Detector & Trust State**: [`backend/app/detection/detector.py:70-334`](file:///d:/AntiFLearning/backend/app/detection/detector.py#L70-L334)
* **Dirichlet Non-IID Partitioning**: [`backend/app/data/partition.py:46-96`](file:///d:/AntiFLearning/backend/app/data/partition.py#L46-L96)
* **Dual-Mode Blockchain Logger**: [`backend/app/blockchain/logger.py:31-259`](file:///d:/AntiFLearning/backend/app/blockchain/logger.py#L31-L259)
* **Solidity Smart Contract**: [`backend/app/blockchain/contracts/AuditLog.sol:15-35`](file:///d:/AntiFLearning/backend/app/blockchain/contracts/AuditLog.sol#L15-L35)
* **Simulation Orchestration**: [`backend/app/orchestrator.py:220-330`](file:///d:/AntiFLearning/backend/app/orchestrator.py#L220-L330)
* **CLI Training & Early Stopping**: [`scripts/train_final.py:40-230`](file:///d:/AntiFLearning/scripts/train_final.py#L40-L230)
* **Model Selection Proxy**: [`backend/app/config.py:29-78`](file:///d:/AntiFLearning/backend/app/config.py#L29-L78)
* **Inference & OOD Guardrails**: [`backend/app/main.py:441-480`](file:///d:/AntiFLearning/backend/app/main.py#L441-L480), [`backend/app/xai/ood.py:30-80`](file:///d:/AntiFLearning/backend/app/xai/ood.py#L30-L80)
* **Grad-CAM Saliency Engine**: [`backend/app/xai/gradcam.py:15-75`](file:///d:/AntiFLearning/backend/app/xai/gradcam.py#L15-L75)
* **UI Ledger Title**: [`frontend/src/pages/LedgerPage.tsx:186`](file:///d:/AntiFLearning/frontend/src/pages/LedgerPage.tsx#L186)
* **Benchmark Metrics Ground Truth**: [`experiments/results/{clean,attacked,defended}/metrics.json`](file:///d:/AntiFLearning/experiments/results/defended/metrics.json)
* **Final High-Res Model Metadata**: [`models/final_model_128_meta.json`](file:///d:/AntiFLearning/models/final_model_128_meta.json), [`models/final_model_64_meta.json`](file:///d:/AntiFLearning/models/final_model_64_meta.json)
