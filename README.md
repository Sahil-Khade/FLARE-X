# AntiFLearning: Federated Healthcare Security Prototype

**Federated Learning with Poisoning Attack Detection and Blockchain Audit Logging for Healthcare.**

AntiFLearning demonstrates a zero-trust federated learning prototype where 8 simulated hospital nodes collaboratively train a pneumonia classification CNN on pediatric chest radiographs (PneumoniaMNIST) without centralizing patient images. Compromised hospitals attempting data poisoning (label-flipping or sign-flipping) are detected via head-weighted blended cosine thresholding (`< -0.10` in warmup rounds 1–2, `< 0.00` from round 3+) with MAD robust Z-score telemetry and 2-strike permanent exclusion. Every verification verdict and canonical SHA-256 record fingerprint is sealed into a tamper-evident audit ledger backed by a local Ganache EVM smart contract (`AuditLog.sol`), or a locally persisted SHA-256 hash-chain fallback when Ganache is unavailable.

---

## Architecture Overview

- **Federated Training Engine**: Plain PyTorch FedAvg (no Flower dependency), with a consistent minimum quorum of 3 accepted clients across both interactive simulations (`orchestrator.py`) and CLI model training (`scripts/train_final.py`).
- **Model Resolutions & Checkpoints**:
  - `28x28` (`PneumoniaCNN`, 2 conv blocks, 105,346 params): Interactive simulation and benchmark scenarios (`experiments/results/`).
  - `64x64` (2 conv blocks, 105,346 params) & `128x128` (3 conv blocks, 494,274 params): Production CLI training (`scripts/train_final.py`), saved to `models/`. `/api/predict` selects the checkpoint with highest validation accuracy and enforces checkpoint/resolution architecture matching.
- **Backend**: FastAPI with async WebSocket streaming (`/ws`) for live event dispatching.
- **Poisoning Defense Engine**: Coordinate-wise median delta consensus, active **head-weighted blended cosine rejection gate** (`0.70 * head_cos + 0.30 * full_cos`), **MAD robust Z-score telemetry** (non-gating), and strict 2-strike permanent exclusion (`100 -> 70 -> 40 < 50`, or `K=2` of `M=3` rejections; no reinstatement). Note that frontend ground-truth attacker badges reflect experiment setup only and are hidden by default so detector behavior stays visually distinct from known configuration.
- **Audit Logging**: Dual-mode tamper-evident ledger — local Ganache EVM smart contract (`AuditLog.sol`) when connected, or a locally persisted SHA-256 hash-chain fallback (a simulated local audit ledger, not an Ethereum blockchain).
- **Clinical Inference & XAI**: PyTorch PneumoniaCNN inference (`128x128` active model) with input sanity guardrails and coarse Grad-CAM visual saliency overlays (decision-support heuristic only — not anatomical lung segmentation or clinical diagnosis).
- **Frontend**: React + Vite + TypeScript single-page application with responsive telemetry, network transmission graph, and audit log inspection.

---

## Prerequisites

- **Python**: 3.10+ (tested on Python 3.12)
- **Node.js**: v18+ and npm
- **Ganache** (Optional local EVM development node for `AuditLog.sol`; simulated local SHA-256 hash-chain fallback included)

---

## Quickstart

### 1. Backend Setup

```bash
# Activate virtual environment
.venv\Scripts\activate   # Windows

# Install Python dependencies
pip install -r backend/requirements.txt

# Start FastAPI backend server (runs on port 8000)
python scripts/start_backend.py
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at `http://localhost:5173`.

### 3. Ganache Blockchain (Optional)

To run a persistent Ganache blockchain instance:

```bash
npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545
```

If Ganache is not running, AntiFLearning automatically falls back to its local cryptographic SHA-256 hash-chain ledger.

### Smart Contract Compilation

The `AuditLog.sol` contract is compiled with:

- **Compiler**: solc **0.8.19**
- **EVM target**: **paris** (no MCOPY opcode — compatible with Ganache v7)
- **Artifact**: `backend/app/blockchain/contract_artifact.json`

To recompile manually:

```bash
python scripts/compile_contract.py
```

---

## Running Automated Scenarios

To execute and record the three standard 10-round evaluation scenarios (`clean`, `attacked`, `defended`):

```bash
python scripts/run_experiments.py 10
```

Results are saved to `experiments/results/{clean,attacked,defended}/`.

---

## Running Tests

Run the backend test suite:

```bash
python -m pytest
```
