# FLARE-X: Federated Healthcare Security Prototype

**Reproducible Federated Learning with Poisoning Attack Detection, Byzantine Robust Baselines, and Tamper-Evident Audit Logging for Healthcare.**

FLARE-X demonstrates a robust federated learning architecture where 8 simulated hospital nodes collaboratively train a pneumonia classification CNN on pediatric chest radiographs (PneumoniaMNIST) without centralizing sensitive patient images. Compromised hospitals attempting data poisoning (label-flipping or sign-flipping) are detected via a head-weighted blended cosine rejection gate (`< -0.10` in warmup rounds 1–2, `< 0.00` from round 3+) with Median Absolute Deviation (MAD) robust Z-score telemetry and a strict 2-strike permanent exclusion policy. Every verification verdict and canonical SHA-256 record fingerprint is sealed into an audit ledger backed by a local Ganache EVM smart contract (`AuditLog.sol`), or a locally persisted cryptographic SHA-256 hash-chain fallback when Ganache is unavailable.

---

## Architecture Overview

```
                      +-----------------------------------------+
                      |       Central Federated Server          |
                      |   (Aggregation: FedAvg / Median /       |
                      |    Trimmed Mean / Krum)                 |
                      +----+-------------------------------+----+
                           |                               ^
        Distribute w_t     |                               |  Trusted Updates
        (Global Model)     |                               |  (Delta_w_i, n_i)
                           v                               |
    +------------------------------------------------------+---------------------+
    |                     PoisonDetector Defense Gate                            |
    |  - Coordinate-wise Median Reference Delta: Delta_w_med                     |
    |  - Head-weighted Blended Cosine: 0.70 * Cos(FC_head) + 0.30 * Cos(Full)    |
    |  - Rejection Gates: Warmup < -0.10, Operational < 0.00                    |
    |  - 2-Strike Quarantine: Trust 100 -> 70 -> 40 (< 50 => Excluded)           |
    |  - Audit Trail: Record Fingerprint SHA-256 -> Blockchain Ledger            |
    +------------------------------+---------------------------------------------+
                                   ^
                                   | Client Updates (Delta_w_i)
            +----------------------+----------------------+
            |                                             |
  +---------+---------+                         +---------+---------+
  | Honest Hospitals  |                         | Compromised Node  |
  | H1-H3, H5-H7      |                         | H4 / H8           |
  | (Non-IID Dir α=2) |                         | (Label Flip / Sign|
  | Admitted (T=100)  |                         | Quarantined (T<50)|
  +-------------------+                         +-------------------+
```

- **Federated Engine**: PyTorch FedAvg (no external heavyweight FL framework dependencies), enforcing a minimum quorum of 3 accepted clients across both interactive simulations (`orchestrator.py`) and reproducible CLI benchmarks (`backend/app/fl/runner.py`).
- **Dynamic FC Decision-Head Slicing**:
  - `28x28` / `64x64` (`PneumoniaCNN`, 2 conv blocks, 105,346 params): FC head = last 100,546 params (`fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`).
  - `128x128` (3 conv blocks, 494,274 params): FC head = last 401,602 params. Dynamic boundary computation prevents the head slice from bleeding into convolutional feature extraction layers.
- **Poisoning Defense Engine**: Coordinate-wise median consensus delta, active **head-weighted blended cosine rejection gate** (`0.70 * head_cos + 0.30 * full_cos`), **MAD robust Z-score telemetry** (non-gating reference), and strict 2-strike permanent exclusion (`100 -> 70 -> 40 < 50`, or `K=2` of `M=3` rejections; zero reinstatement).
- **Audit Logging**: Dual-mode tamper-evident ledger — local Ganache EVM smart contract (`AuditLog.sol`) when connected, or an isolated cryptographic SHA-256 hash-chain fallback.
- **Clinical Inference & XAI**: PyTorch PneumoniaCNN inference (`128x128` active model) with input sanity guardrails (aspect ratio, blank/flat detection, extreme channel difference) and coarse Grad-CAM visual saliency overlays (heuristic visualization only — not anatomical lung segmentation).
- **Full-Stack Web Interface**: FastAPI backend with async WebSocket streaming (`/ws`) and React + Vite + TypeScript frontend.

---

## Directory Structure

```
FLARE-X/
├── backend/
│   ├── app/
│   │   ├── blockchain/          # EVM Ganache smart contract client and SHA-256 mock ledger
│   │   ├── data/                # MedMNIST data loaders and Dirichlet non-IID partitioner
│   │   ├── detection/           # PoisonDetector: blended cosine, MAD telemetry, persistent gate
│   │   ├── fl/                  # Federated learning: runner.py, server.py, client.py, model.py
│   │   ├── xai/                 # Input OOD guardrails and PyTorch Grad-CAM explainability
│   │   ├── config.py            # Unified system hyperparameters and single source of truth
│   │   ├── main.py              # FastAPI REST endpoints and WebSocket event streamer
│   │   ├── orchestrator.py      # Interactive simulation runner
│   │   └── state.py             # Live telemetry state store
│   └── tests/                   # Pytest automated test suite (blockchain, detector, FL, OOD, API)
├── experiments/
│   ├── ganache_run/             # Local Ganache EVM simulation & latency benchmark
│   ├── results/                 # Baseline simulation runs (clean, attacked, defended Table IV)
│   └── v2/                      # Reproducible v2 benchmarks & empirical evidence (n=10)
│       ├── determinism_check.json       # Bit-identical verification across scenarios (P0)
│       ├── multiseed_v2.json            # 10-seed benchmark (n=10, seeds 42-51) with sample std (P0)
│       ├── multiseed_v2_partition.json  # Partition-varying Dirichlet benchmark (n=10) (P0)
│       ├── ablation_stateless.json      # Stateless gate vs persistent quarantine ablation (n=10) (P1)
│       ├── drift_diagnostics.json       # Late-round update L2 norm and cosine drift telemetry (P1)
│       ├── drift_diagnostics.png        # Visualization plot of honest vs attacker drift (P1)
│       ├── baselines.json               # Byzantine baselines: Median, Trimmed Mean, Krum (n=10) (P1)
│       ├── baselines_3attackers.json    # Byzantine baselines at 3 attackers with Wilcoxon tests (n=10)
│       ├── attacker_sweep.json          # Malicious client ratio sweep: 1, 2, 3, 4 of 8 (n=10) (P1)
│       ├── resolution128.json           # 128x128 resolution benchmark (n=5)
│       ├── stats_holm.json              # Holm-Bonferroni corrected p-values across 22 Wilcoxon tests
│       └── REPORT.md                    # Comprehensive empirical report & reproduction log
├── frontend/                    # Vite + React + TypeScript interactive UI
├── models/                      # Production model checkpoints (final_model_64, final_model_128)
├── samples/                     # 15 clinical chest X-ray test samples and manifest.json
├── scripts/
│   ├── verify_determinism_v2.py         # Determinism verification script
│   ├── run_v2_multiseed_benchmarks.py   # Multi-seed v2 & partition benchmark runner
│   ├── run_v2_p1_experiments.py         # P1 empirical experiments runner
│   ├── start_backend.py                 # FastAPI backend launcher
│   └── compile_contract.py              # solc smart contract compiler
└── README.md
```

---

## Prerequisites

- **Operating System**: Windows 10/11, Linux, or macOS
- **Python**: 3.10+ (tested on Python 3.12)
- **Node.js**: v18+ and npm
- **Ganache** (Optional local EVM development node; fallback mock ledger automatically used if offline)

---

## Quickstart

### 1. Python Environment Setup

```bash
# Clone the repository
git clone https://github.com/livestack404/FLARE-X.git
cd FLARE-X

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows PowerShell / CMD
# source .venv/bin/activate   # Linux / macOS

# Install backend dependencies
pip install -r backend/requirements.txt
```

### 2. Launch FastAPI Backend

```bash
python scripts/start_backend.py
```
Backend runs on `http://127.0.0.1:8000`. Swagger API docs available at `http://127.0.0.1:8000/docs`.

### 3. Launch Frontend UI

```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` or `http://localhost:3000` in your browser.

### 4. Optional Local Ganache Blockchain

```bash
npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545
```
If Ganache is not running, FLARE-X automatically falls back to its internal cryptographic SHA-256 hash-chain ledger.

---

## Reproducing Paper Experiments (experiments/v2/)

All reproducible experiment runs are executed via the unified execution path in `backend/app/fl/runner.py`.

### 1. Determinism Verification (P0)

Verifies bit-identical metrics and final-weights SHA-256 hashes across repeated executions of seed 42:

```bash
python scripts/verify_determinism_v2.py
```
- **Output**: `experiments/v2/determinism_check.json`
- **Expected Outcome**: `all_scenarios_bit_identical: true`
- **Runtime**: ~1.5 minutes on CPU.

### 2. Multi-Seed Benchmark v2 ($n=10$) & Partition Benchmark (P0)

Executes 10-round FL across seeds 42–51 for Clean, Attacked, and Defended scenarios, followed by Dirichlet partition-varying tests:

```bash
python scripts/run_v2_multiseed_benchmarks.py
```
- **Outputs**:
  - `experiments/v2/multiseed_v2.json` (seeds 42–51, fixed partition seed 445)
  - `experiments/v2/multiseed_v2_partition.json` (seeds 42–46, varying partition seed)
- **Runtime**: ~6–8 minutes on CPU.

### 3. Empirical Extensions & Baselines (P1)

Executes the four P1 empirical studies:

```bash
python scripts/run_v2_p1_experiments.py
```
- **Outputs**:
  - `experiments/v2/ablation_stateless.json` (Stateless gate vs persistent quarantine ablation)
  - `experiments/v2/drift_diagnostics.json` & `experiments/v2/drift_diagnostics.png` (Update L2 norm and cosine drift diagnostics)
  - `experiments/v2/baselines.json` (Byzantine robust baselines: FedAvg, Median, Trimmed Mean, Krum)
  - `experiments/v2/attacker_sweep.json` (Malicious client ratio sweep: 1, 2, 3, 4 of 8)
- **Runtime**: ~8–10 minutes on CPU.

---

## Summary of Results

### Multi-Seed Benchmark ($n=10$, Seeds 42–51, 10 Rounds)

| Scenario | Accuracy (Mean ± Std) | Sensitivity (Mean ± Std) | Specificity (Mean ± Std) | F1-Score (Mean ± Std) | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | **86.80% ± 0.46%** | 93.26% ± 2.11% | 76.03% ± 4.22% | 0.8982 ± 0.0029 | 0.9244 |
| **Attacked (25% LF)** | **73.01% ± 3.49%** | 59.77% ± 6.06% | 95.09% ± 0.88% | 0.7330 ± 0.0456 | 0.9203 |
| **FLARE-X Defended** | **86.41% ± 1.08%** | **93.80% ± 2.36%** | **74.10% ± 5.98%** | **0.8962% ± 0.0064** | **0.9226** |

FLARE-X successfully restores **99.55%** of clean baseline accuracy and **100.58%** of clean sensitivity under active Byzantine label-flipping attacks.

---

## Running Automated Tests

Run the test suite via pytest:

```bash
python -m pytest backend/tests/test_detector.py backend/tests/test_fl.py backend/tests/test_blockchain.py backend/tests/test_xai_ood.py
```
All unit tests validate detection gates, layer boundary parameter counts, model weight hashing, and audit ledger integrity.
