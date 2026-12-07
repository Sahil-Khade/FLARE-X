# FLARE-X: Federated Healthcare Security & Audit Platform

**Reproducible Federated Learning with Poisoning Attack Detection, Byzantine-Robust Baselines, Tamper-Evident Audit Logging, and Explainable Clinical Inference.**

FLARE-X demonstrates how multiple hospitals can collaboratively train a pediatric pneumonia classifier on chest radiographs (**PneumoniaMNIST**) **without ever sharing or centralizing patient images**, while automatically defending against compromised hospitals attempting model-poisoning attacks (label-flipping or sign-flipping) and sealing every verification verdict into a tamper-evident audit ledger.
FLARE-X lets 8 simulated hospitals collaboratively train a pediatric pneumonia classifier on chest radiographs (**PneumoniaMNIST**) **without centralizing patient images**, while automatically catching compromised hospitals attempting model poisoning (label-flipping or sign-flipping) and sealing every decision into a tamper-evident audit ledger.

![FLARE-X Architecture](docs/images/architecture.png)

---

## Table of Contents

1. [Why FLARE-X? (The Problem & Solution)](#why-flare-x-the-problem--solution)
2. [Key Capabilities](#key-capabilities)
3. [Architecture & Defense Pipeline](#architecture--defense-pipeline)
   - [System Overview Diagram](#system-overview-diagram)
   - [6-Phase Round Lifecycle](#6-phase-round-lifecycle)
   - [How Poisoning Detection Works](#how-poisoning-detection-works)
   - [Why Stateful 2-Strike Quarantine Matters](#why-stateful-2-strike-quarantine-matters)
   - [Tamper-Evident Audit Ledger (Ganache & Hash-Chain Fallback)](#tamper-evident-audit-ledger-ganache--hash-chain-fallback)
4. [Module Separation & Directory Structure](#module-separation--directory-structure)
5. [Prerequisites & Quickstart](#prerequisites--quickstart)
6. [Using the Web Application](#using-the-web-application)
7. [API Reference](#api-reference)
8. [Model Architectures & Clinical Guardrails](#model-architectures--clinical-guardrails)
9. [Empirical Results & Reproducing Paper Experiments](#empirical-results--reproducing-paper-experiments)
10. [Training Production Models](#training-production-models)
11. [Automated Test Suite](#automated-test-suite)
12. [Documentation & Design Decisions](#documentation--design-decisions)
- [Why FLARE-X?](#why-flare-x)
- [How the Defense Works](#how-the-defense-works)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Web App & API Overview](#web-app--api-overview)
- [Models, Guardrails & XAI](#models-guardrails--xai)
- [Empirical Benchmarks & Reproduction](#empirical-benchmarks--reproduction)
- [Automated Tests](#automated-tests)

---

## Why FLARE-X? (The Problem & Solution)
## Why FLARE-X?

Hospitals cannot freely pool patient chest X-rays into a central server because of medical privacy regulations (such as HIPAA and GDPR). **Federated Learning (FL)** solves this by sending the model to each hospital, training locally on private patient data, and averaging only the resulting weight updates (`FedAvg`).
Hospitals cannot pool raw chest X-rays centrally due to medical privacy rules. Standard **Federated Averaging (`FedAvg`)** keeps images local, but blindly trusts every client update. When 2 of 8 hospitals flip labels (`Normal <-> Pneumonia`), `FedAvg` clinical sensitivity collapses from **93.26% to 59.77%** (missing ~40% of pneumonia cases).

However, standard `FedAvg` blindly trusts every participating hospital. If even 2 out of 8 hospitals are compromised and perform a **label-flipping attack** (training on Pneumonia X-rays labeled as Normal and vice versa):
- At `28x28` resolution, average accuracy drops from **86.80%** to **73.01%**, and **clinical sensitivity collapses from 93.26% to 59.77%** — meaning ~40% of real pneumonia cases are missed.
- At `128x128` resolution, sensitivity drops even further from **95.18% to 55.85%**.
FLARE-X prevents this collapse while keeping **0 honest hospital exclusions**:
1. **Head-Weighted Blended Cosine Gate**: Label-flipping inverts the classification head (`fc1 + fc2`) while leaving early convolutional filters partially aligned. FLARE-X scores `0.70 * cos(FC_head) + 0.30 * cos(Full)` against the coordinate-wise median delta.
2. **2-Strike Permanent Quarantine**: Trust starts at `100` (`-30` reject, `+10` accept). Two rejections drop trust to `40` (`< 50`) or trigger `K=2` of `M=3`, permanently excluding the compromised node with zero reinstatement.
3. **Tamper-Evident Audit Ledger**: Records canonical SHA-256 verdict fingerprints to a local **Ganache EVM smart contract** (`AuditLog.sol`) or an automatic **SHA-256 hash-chain fallback**.

**FLARE-X** stops this collapse with three core safeguards:
1. **Head-Weighted Blended Cosine Gate**: Label-flipping alters the classification decision head (`fc1` + `fc2`) far more strongly than early convolutional edge/texture filters. FLARE-X isolates the FC head and scores each update against the coordinate-wise median consensus (`0.70 * head_cos + 0.30 * full_cos`), catching inverted updates before they poison the global model.
2. **2-Strike Permanent Quarantine**: Once the global model begins converging, a stateless per-round filter can be fooled by late-round score drift. FLARE-X tracks trust scores (`100 -> 70 -> 40 < 50`) and a sliding rejection window (`K=2` rejections in `M=3` rounds), permanently excluding repeat offenders while maintaining **0 false exclusions of honest hospitals** across benchmark runs.
3. **Cryptographic Audit Trail**: Every hospital verdict and canonical SHA-256 record fingerprint is written to either a local **Ganache EVM smart contract** (`AuditLog.sol`) or an isolated **SHA-256 hash-chain ledger**, letting auditors verify that no verdicts were altered after the fact.

---

## Key Capabilities
## How the Defense Works

- **Zero Heavyweight FL Framework Dependencies**: Pure PyTorch `FedAvg` + Byzantine-robust aggregators (`Median`, `Trimmed Mean`, `Krum`) with a strict minimum quorum of **3 accepted clients** across both the live UI orchestrator and CLI benchmark runner.
- **Blind, Ground-Truth-Isolated Detection**: The `PoisonDetector` receives only anonymous parameter update vectors (`Delta_w_i`). It never sees client ground-truth labels or simulated attacker flags; ground truth is used strictly for post-run reporting and optional UI overlays.
- **Resolution-Aware FC Head Slicing**: Dynamically computes exact `fc1 + fc2` parameter boundaries across `28x28` (`100,546` head params / `105,346` total), `64x64` (`100,546` / `105,346`), and `128x128` (`401,602` / `494,274`) so the head slice never bleeds into convolutional layers.
- **Interactive Real-Time Dashboard**: FastAPI + WebSocket (`/ws`) backend paired with a React + TypeScript + Vite UI featuring pause/resume/single-step execution, live network topology visualization, cosine/accuracy charts, and tamper-demonstration tools.
- **Clinical Inference & Explainability (XAI)**: High-resolution `128x128` `PneumoniaCNN` inference with automated out-of-distribution (OOD) image sanity checks, low-confidence warnings (`< 0.70`), and coarse PyTorch Grad-CAM visual saliency overlays.

---

## Architecture & Defense Pipeline

### System Overview Diagram

```text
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
    |  - Head-Weighted Blended Cosine: 0.70 * Cos(FC_head) + 0.30 * Cos(Full)    |
    |  - Rejection Gates: Warmup < -0.10 (R1-2), Operational < 0.00 (R3+)        |
    |  - 2-Strike Quarantine: Trust 100 -> 70 -> 40 (< 50 => Excluded)           |
    |  - Audit Trail: Record Fingerprint SHA-256 -> Blockchain / Hash-Chain      |
    +------------------------------+---------------------------------------------+
                                   ^
                                   | Client Updates (Delta_w_i)
            +----------------------+----------------------+
            |                                             |
  +---------+---------+                         +---------+---------+
  | Honest Hospitals  |                         | Compromised Nodes |
  | H1-H3, H5-H7      |                         | H4 / H8           |
  | (Non-IID Dir a=2) |                         | (Label Flip /     |
  | Admitted (T=100)  |                         |  Sign Flip)       |
  +-------------------+                         +-------------------+
```

### 6-Phase Round Lifecycle
Each communication round (`backend/app/orchestrator.py`) streams 6 phases over WebSocket (`/ws`):
1. **Broadcast** global weights $w_t$ to `H1`–`H8` (Non-IID Dirichlet $\alpha = 2.0$, $\ge 200$ samples/node).
2. **Local Training** on private hospital data (compromised nodes `H4`, `H8` apply label-flip or sign-flip).
3. **Update Submission** of parameter deltas $\Delta w_i = w_i^{(local)} - w_t$ and SHA-256 update hashes.
4. **Blind Detection** (`PoisonDetector` sees only anonymous $\Delta w_i$, never ground-truth flags):
   - **Warm-up (Rounds 1–2)**: Reject if $S_{\text{blended}} < -0.10$
   - **Operational (Round 3+)**: Reject if $S_{\text{blended}} < 0.00$
   - **Caps & Quorum**: Max `3` rejections/round (lowest cosine first); min `3` accepted clients required to aggregate.
   - **MAD Robust Z-Score**: Logged as non-gating telemetry for UI and audit inspection.
5. **FedAvg Aggregation** over accepted updates, followed by validation evaluation.
6. **Audit Logging** of decision fingerprints to Ganache or `mock_ledger.json`.

Each communication round in the live simulation (`backend/app/orchestrator.py`) progresses through 6 observable phases streamed to the frontend over `/ws`:
### Why Persistent Quarantine Beats Stateless Filtering
As honest models converge, honest update norms shrink (`1.90 -> 0.86–1.09`) while attacker norms grow (`2.17 -> 3.24`), pulling the all-client median enough for attacker blended cosine scores to drift positive (`-0.25` to `+0.36`) even though their alignment to the true honest mean stays negative. A **stateless** gate readmits **64/160** round 3–10 attacker updates (collapsing in 4/10 seeds), whereas FLARE-X's 2-strike quarantine admits only **1/160**.

1. **Global Model Broadcast (`global_model_broadcast`)**: The server distributes global weights $w_t$ to all 8 hospital nodes (`H1`–`H8`).
2. **Local Training (`client_training`)**: Each hospital trains locally for `local_epochs` (default `1` in simulation, `2` in production CLI training) on its private Dirichlet non-IID slice ($\alpha = 2.0$, minimum 200 samples per node). Compromised nodes (`H4`, `H8` by default) invert labels (`0 <-> 1`) or flip/scale update signs.
3. **Update Submission (`client_update_sent`)**: Each client sends its parameter delta $\Delta w_i = w_i^{(local)} - w_t$, sample count $n_i$, and deterministic SHA-256 update hash.
4. **Blind Poison Detection (`detection_complete`)**: `PoisonDetector` scores all updates against the coordinate-wise median delta $\Delta w_{\text{med}}$ and returns `Accepted`, `Rejected`, or `Excluded` verdicts.
5. **Quorum-Guarded Aggregation (`aggregation_complete`)**: Accepted updates are aggregated via `FedAvg` (requiring at least **3 accepted clients**), and the new global model $w_{t+1}$ is evaluated on the held-out validation set.
6. **Tamper-Evident Audit Logging (`ledger_written`)**: Canonical decision records are hashed and appended to the active ledger (`Ganache` or local SHA-256 hash-chain).
<details>
<summary>View late-round score & L2 norm drift plot (Seed 42)</summary>

### How Poisoning Detection Works
![FLARE-X Drift Diagnostics](experiments/v2/drift_diagnostics.png)

| Mechanism | Rule / Formula | Purpose |
|---|---|---|
| **Consensus Reference** | $\Delta w_{\text{med}} = \text{median}(\Delta w_1, \dots, \Delta w_N)$ | Coordinate-wise median resists outlier distortion when computing group direction |
| **Blended Cosine Score** | $S_i = 0.70 \cdot \cos(\Delta w_{i,\text{head}}, \Delta w_{\text{med,head}}) + 0.30 \cdot \cos(\Delta w_i, \Delta w_{\text{med}})$ | Focuses 70% weight on `fc1 + fc2`, where label-flip inversions are strongest |
| **Warm-up Gate (Rounds 1–2)** | Reject if $S_i < -0.10$ | Allows benign non-IID variance during early random initialization |
| **Operational Gate (Round 3+)** | Reject if $S_i < 0.00$ | Rejects updates whose decision-head direction opposes consensus |
| **Per-Round Cap & Quorum** | Max `3` rejections/round (lowest $S_i$ first); min `3` accepted clients | Prevents honest-client mass rejection and ensures valid aggregation |
| **MAD Robust Z-Score** | Computed on $S_i$ using Median Absolute Deviation (`MAD_THRESHOLD = 4.50`) | **Advisory telemetry only** (logged to UI/ledger; does not gate rejection) |
| **Trust & Quarantine** | Start `100`; `-30` on reject, `+10` on accept (max `100`); Exclude if `trust < 50` or `K=2` of last `M=3` rejected | Two rejections drop trust `100 -> 70 -> 40`, permanently excluding the node with zero reinstatement |
</details>

### Why Stateful 2-Strike Quarantine Matters

During late training rounds (`R3–R10`), honest gradient norms shrink as the model converges (`1.90 -> 0.86–1.09`), while persistent attacker norms grow (`2.17 -> 3.24`). When the coordinate-wise median is computed across all 8 nodes, attacker coordinates can partially pull the median direction, causing attackers' blended cosine to the median to drift into positive territory (`-0.25` to `+0.36`) even though their cosine to the true honest mean stays strictly negative (`-0.036` to `-0.520`).

- A **stateless** per-round gate readmits attackers in **64 of 160** round 3–10 opportunities (`40.0%`), causing accuracy collapse in **4 of 10** seeds (`81.28% ± 7.19%`).
- **Full FLARE-X** with 2-strike permanent quarantine admits only **1 of 160** round 3–10 attacker updates (`0.6%`), maintaining **`86.41% ± 1.08%`** accuracy across 10 seeds.

### Tamper-Evident Audit Ledger (Ganache & Hash-Chain Fallback)

- **On-chain / ledger payload**: Only the canonical SHA-256 fingerprint of each decision record, `round`, `hospitalId`, and `status` code (`0=Rejected`, `1=Accepted`, `2=Excluded`) are written to the smart contract or hash-chain. Raw patient images and model weights are **never** stored on-chain.
- **Ganache Mode**: Uses `AuditLog.sol` (Solidity `^0.8.19`, EVM target `paris`) at `http://127.0.0.1:8545`. Automatically deploys the contract if no valid persisted contract address is bound.
- **Fallback Mode**: If Ganache is offline, FLARE-X seamlessly switches to a locally persisted SHA-256 hash-chain (`backend/app/blockchain/mock_ledger.json`) paired with `local_records.json`.
- **Tamper Demonstration**: The UI and API (`/api/ledger/tamper`) mutate only the local copy (`local_records.json`), causing `/api/ledger/verify` to detect the exact tampered index and fingerprint mismatch until `/api/ledger/restore` reverts it from `local_records_backup.json`.

---

## Module Separation & Directory Structure
## Project Structure

FLARE-X enforces strict architectural isolation in `backend/app/` so changes in one subsystem cannot silently corrupt another:
- `fl/` knows only PyTorch models, training, attacks, and aggregation.
- `detection/` imports **nothing** from `fl/` or `blockchain/`.
- `blockchain/` handles only audit logging and verification and never influences training.
- `orchestrator.py` is the **only** module that coordinates `fl/`, `detection/`, and `blockchain/`.
Strict module isolation prevents cross-contamination: `fl/` knows only training/aggregation, `detection/` imports nothing from `fl/` or `blockchain/`, `blockchain/` never alters training, and `orchestrator.py` coordinates all three.

```text
FLARE-X/
├── backend/
│   ├── app/
│   │   ├── blockchain/              # Ganache Web3 client (AuditLog.sol) + SHA-256 hash-chain fallback
│   │   ├── data/                    # PneumoniaMNIST loader & Dirichlet non-IID partitioner
│   │   ├── detection/               # PoisonDetector: blended cosine, MAD telemetry, 2-strike quarantine
│   │   ├── fl/                      # FL engine: runner.py (unified benchmarks), server.py, client.py, model.py, attack.py
│   │   ├── xai/                     # OOD image sanity guardrails & PyTorch Grad-CAM overlays
│   │   ├── config.py                # Single source of truth for hyperparameters, paths & scenarios
│   │   ├── main.py                  # FastAPI REST endpoints & WebSocket event streamer
│   │   ├── orchestrator.py          # Interactive 6-phase simulation runner
│   │   └── state.py                 # Live runtime & WebSocket connection state
│   ├── tests/                       # Pytest suite (detector, FL, blockchain, XAI/OOD, API, predict)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/              # NetworkGraph, ControlsPanel, AccuracyChart, SimilarityChart, CheckTable, RoundLog, etc.
│   │   ├── pages/                   # LearnPage, Dashboard, PredictPage, LedgerPage, AboutPage
│   │   ├── data/                    # Guided walkthrough steps (learnSteps.ts)
│   │   └── App.tsx                  # WebSocket client, simulation state, tab routing
│   ├── package.json
│   └── vite.config.ts               # Dev proxy (/api & /ws -> http://127.0.0.1:8000)
├── models/                          # Production checkpoints (final_model_64.pth, final_model_128.pth + *_meta.json)
├── samples/                         # 15 exported 128x128 test chest X-rays + manifest.json
├── sample_images/                   # Legacy normal, pneumonia & invalid OOD test images
├── experiments/
│   ├── ganache_run/                 # Ganache EVM latency & simulation benchmark artifacts
│   ├── results/                     # Simulation outputs (clean, attacked, defended)
│   └── v2/                          # Reproducible empirical validation suite & REPORT.md
├── scripts/                         # Launchers, training CLI, contract compiler & experiment runners
├── ASSUMPTIONS.md                   # Formal design assumptions & parameter justifications
└── README.md
├── backend/app/
│   ├── blockchain/       # Ganache AuditLog.sol client + SHA-256 hash-chain fallback
│   ├── data/             # PneumoniaMNIST loader & Dirichlet non-IID partitioner
│   ├── detection/        # PoisonDetector (blended cosine, MAD telemetry, 2-strike quarantine)
│   ├── fl/               # runner.py (benchmarks), server.py, client.py, model.py, attack.py
│   ├── xai/              # OOD image sanity guardrails & PyTorch Grad-CAM
│   ├── config.py         # Single source of truth for hyperparameters & scenarios
│   ├── main.py           # FastAPI REST endpoints & /ws event stream
│   └── orchestrator.py   # Interactive 6-phase simulation runner
├── backend/tests/        # Pytest suite (detector, FL, blockchain, XAI/OOD, API, predict)
├── frontend/src/         # React + TypeScript + Vite UI (5 tabs)
├── models/               # Pretrained checkpoints (final_model_64.pth, final_model_128.pth)
├── samples/              # 15 test chest X-rays (128x128) + manifest.json
├── experiments/v2/       # Reproducible v2 benchmarks & REPORT.md
└── scripts/              # Launchers, model training CLI, contract compiler & experiment runners
```

---

## Prerequisites & Quickstart
## Quickstart

### Prerequisites
- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.10+ (tested on Python 3.12)
- **Node.js**: v18+ and npm
- **Ganache** *(Optional)*: Local EVM node on port `8545` (if offline, the SHA-256 hash-chain fallback is used automatically)
**Prerequisites**: Python 3.10+ (tested 3.12), Node.js v18+, and optionally Ganache on port `8545`.

### 1. Clone & Install Backend Dependencies

### 1. Backend Setup & Launch
```bash
git clone https://github.com/Sahil-Khade/FLARE-X.git
cd FLARE-X

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows PowerShell / CMD
# source .venv/bin/activate   # Linux / macOS

# Install Python dependencies
.venv\Scripts\activate       # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r backend/requirements.txt
```

### 2. Start the FastAPI Backend

```bash
python scripts/start_backend.py
```
- Backend API runs at `http://127.0.0.1:8000`
- Interactive Swagger / OpenAPI docs: `http://127.0.0.1:8000/docs`
Runs at `http://127.0.0.1:8000` (Swagger docs at `/docs`).

### 3. Install & Launch the Frontend UI

Open a second terminal:

### 2. Frontend Setup & Launch
```bash
cd frontend
npm install
npm run dev
```
- Open **`http://127.0.0.1:3000`** in your browser (Vite proxies `/api` and `/ws` automatically to `127.0.0.1:8000`).
Open **`http://127.0.0.1:3000`** (Vite proxies `/api` and `/ws` to port `8000`).

### 4. Optional: Connect Local Ganache Blockchain

If you want real local EVM smart-contract transactions instead of the simulated hash-chain:

### 3. Optional Local Ganache Node
```bash
npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545
```
Start Ganache **before** launching the backend (or reset the ledger after starting Ganache). The UI header badge switches automatically between `Ganache (local blockchain)` and `Local ledger (simulated chain)`.
If Ganache is not running, FLARE-X automatically falls back to its local SHA-256 hash-chain ledger.

> [!NOTE]
> If you modify `backend/app/blockchain/contracts/AuditLog.sol`, recompile `contract_artifact.json` using `python scripts/compile_contract.py` (uses `py-solc-x` with `solc 0.8.19`).

---

## Using the Web Application
## Web App & API Overview

The frontend (`frontend/src/pages/`) is organized into 5 tabs:
### Interactive Tabs (`frontend/src/pages/`)
- **Learn**: Visual step-by-step guide to FL, poisoning attacks, and cosine defense.
- **Simulation**: Real-time 8-hospital graph, scenario presets (`Normal`, `Attacked`, `Defended`), pause/step/reset controls, optional ground-truth overlay, cosine/accuracy charts, and round logs.
- **Predict**: Upload any image or test the 15 clinical chest X-ray samples with OOD rejection and interactive Grad-CAM heatmaps.
- **Ledger**: Inspect SHA-256 verdict records, run **Verify Integrity**, simulate a **Tamper Demo** (mutates local copy only), and **Restore** from backup.
- **About**: Concise summary of module isolation, equations, and OOD checks.

| Tab | What It Does | Key Actions |
|---|---|---|
| **Learn** | Interactive visual walkthrough of federated learning, label-flipping attacks, and cosine defense | Step through guided concepts and jump directly to Simulation or Predict |
| **Simulation** | Live 8-hospital FL control room over WebSocket | Pick a scenario (`Normal`, `Under attack, no protection`, `Under attack, with protection`), **Start / Pause / Resume / Step / Stop / Reset**, toggle **Overlay Sim Ground Truth**, inspect per-round cosine scores, accuracy curve, and round logs |
| **Predict** | Clinical chest X-ray inference & Grad-CAM XAI | Click any of the 15 benchmark X-rays or upload your own image; inspect softmax probabilities, low-confidence alerts (`< 70%`), OOD rejection messages, and adjustable Grad-CAM overlay |
| **Ledger** | Audit trail & tamper-detection workbench | Search hospital/round records, inspect SHA-256 fingerprints, run **Verify Integrity**, trigger a **Tamper Demo** (modifies local copy only), and **Restore** from backup |
| **About** | Architecture & methodology summary | Review module isolation, blended cosine equations, and OOD guardrail rules |
### Key Endpoints (`backend/app/main.py`)
| Endpoint | Purpose |
|---|---|
| `WS /ws` | Live 6-phase training telemetry & `pause`/`resume`/`stop` commands |
| `POST /api/start`, `/pause`, `/resume`, `/step`, `/stop`, `/reset` | Simulation lifecycle control (`409` on overlapping start or active reset) |
| `GET /api/status`, `/api/config`, `/api/results` | Runtime state, hyperparameters, and Clean/Attacked/Defended comparison metrics |
| `GET /api/ledger`, `/api/ledger/verify`, `POST /api/ledger/tamper`, `/restore` | Audit log inspection, cryptographic verification, and tamper/restore demo |
| `POST /api/predict`, `/api/predict/sample/{id}`, `GET /api/samples`, `/api/model-info` | Clinical X-ray inference, OOD guardrails, Grad-CAM, and active checkpoint metadata |

---

## API Reference
## Models, Guardrails & XAI

All routes are defined in `backend/app/main.py`:
| Resolution | Architecture | Total Params | FC Head Params | Checkpoint Metrics |
|---|---|---:|---:|---|
| **28×28** | 2-conv CNN | 105,346 | 100,546 | Interactive simulation & benchmarks |
| **64×64** | 2-conv CNN | 105,346 | 100,546 | `final_model_64.pth` — 96.37% val / 85.10% test acc |
| **128×128** | 3-conv CNN | 494,274 | 401,602 | `final_model_128.pth` — **96.56% val / 89.42% test acc / 97.44% sens** |

| Method | Endpoint | Description |
|---|---|---|
| `WS` | `/ws` | Real-time stream of training phases, verdicts, metrics, and ledger writes; accepts `pause`/`resume`/`stop` commands |
| `POST` | `/api/start` | Starts a background simulation (`RunConfig`); returns `409 Conflict` if a run is already in progress |
| `POST` | `/api/pause` / `/api/resume` / `/api/step` / `/api/stop` / `/api/reset` | Live simulation playback controls (`409` on reset while actively running) |
| `GET` | `/api/status` | Runtime status, active round/scenario, blockchain mode, ledger count, and active inference model info |
| `GET` | `/api/config` | Preset scenarios (`clean`, `attacked`, `defended`) and default hyperparameters |
| `GET` | `/api/ledger` | Returns audit decision records (`limit` query param supported) |
| `GET` | `/api/ledger/verify` | Recomputes canonical SHA-256 fingerprints and verifies against Ganache or `mock_ledger.json` |
| `POST` | `/api/ledger/tamper?index=0` | Mutates only the local record copy to demonstrate tamper detection |
| `POST` | `/api/ledger/restore` | Restores `local_records.json` from `local_records_backup.json` |
| `POST` | `/api/ledger/reset` | Clears ledger entries from memory and disk |
| `GET` | `/api/model-info` | Metadata of the active highest-validation checkpoint |
| `GET` | `/api/samples` & `/api/samples/download` | Lists the 15 test X-ray samples (with base64 data URLs) or downloads them as a ZIP |
| `POST` | `/api/predict` | Runs OOD guardrails + `PneumoniaCNN` inference + Grad-CAM on an uploaded image |
| `POST` | `/api/predict/sample/{sample_id}` | Runs inference on a preset sample and compares against its manifest ground-truth label |
| `GET` | `/api/results` | Aggregated metrics across `clean`, `attacked`, and `defended` runs |
| `GET` | `/api/results/{scenario}/csv` & `/api/results/{scenario}/replay` | Downloads per-round CSV metrics or full event sequence JSON |
![Clinical Inference & Grad-CAM Showcase](docs/images/xai_gradcam_showcase.png)

---
- **Dynamic Head Slicing**: `compute_head_slice_length()` computes exact `fc1 + fc2` boundaries (`100,546` vs `401,602`) so the slice never bleeds into `conv3` at 128px.
- **Fail-Closed Loading**: Missing or mismatched checkpoints return **HTTP 503 (`"Model not loaded"`)**.
- **OOD Guardrails**: Rejects corrupt files, dimensions `< 32 px`, aspect ratio `< 0.4` or `> 2.5`, flat/blank images (`std < 8`), and color photos (`channel diff > 20/255`). Soft caution banner triggers below `0.70` confidence.

## Model Architectures & Clinical Guardrails

### `PneumoniaCNN` Configurations (`backend/app/fl/model.py`)

| Resolution | Conv Blocks | Total Params | FC Head Params (`fc1 + fc2`) | Role in FLARE-X |
|---|---|---|---|---|
| **28×28** | 2 conv blocks (`16 -> 32`) | `105,346` | `100,546` | Fast interactive browser simulation & core benchmarks |
| **64×64** | 2 conv blocks (`16 -> 32`) | `105,346` | `100,546` | Medium-res checkpoint (`final_model_64.pth`: 96.37% val / 85.10% test acc) |
| **128×128** | 3 conv blocks (`32 -> 64 -> 128`) | `494,274` | `401,602` | **Active clinical inference model** (`final_model_128.pth`: **96.56% val / 89.42% test acc / 97.44% sensitivity**) |

`get_selected_final_model()` in `backend/app/config.py` automatically selects the checkpoint in `models/` with the highest validation accuracy and verifies architectural alignment (`conv3.weight` presence for 128px) before loading. If no valid checkpoint exists, `/api/predict` fails closed with **HTTP 503 (`"Model not loaded"`)**.

### OOD Input Guardrails & Explainability Caveats (`backend/app/xai/`)
- **Hard Rejections** (`status: "rejected"`, `is_ood: true`):
  - Undecodable / corrupt image files
  - Either dimension `< 32 px`
  - Extreme aspect ratio (`< 0.4` or `> 2.5`)
  - Blank / flat images (grayscale standard deviation `< 8`)
  - Strongly colored non-radiograph images (mean RGB channel difference `> 20 / 255`)
- **Soft Uncertainty Warning**: Predictions with `max(softmax) < 0.70` return `"uncertain": true` so the UI displays a caution banner.
- **Grad-CAM Saliency**: Heatmaps highlight regions of highest final-convolutional-layer activation as a visual heuristic only — **not** anatomical lung segmentation or clinical diagnosis.

---

## Empirical Results & Reproducing Paper Experiments
## Empirical Benchmarks & Reproduction

All reproducible benchmark runs execute through the unified engine in `backend/app/fl/runner.py`. Full tables, statistical tests (Wilcoxon signed-rank + Holm-Bonferroni corrections across 22 tests), and per-seed breakdowns are documented in [experiments/v2/REPORT.md](experiments/v2/REPORT.md).
![FLARE-X vs Byzantine-Robust Baselines](docs/images/benchmark_comparison.png)

### Summary: Multi-Seed Benchmark (`n=10`, Seeds 42–51, 10 Rounds, 28×28)

| Scenario | Accuracy (Mean ± Std) | Sensitivity (Mean ± Std) | Specificity (Mean ± Std) | F1-Score (Mean ± Std) | AUC |
### Multi-Seed Benchmark (`n=10`, Seeds 42–51, 10 Rounds, 28×28)
| Scenario | Accuracy (Mean ± Std) | Sensitivity (Mean ± Std) | Specificity (Mean ± Std) | F1-Score | AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Clean Baseline** | **86.80% ± 0.46%** | 93.26% ± 2.11% | 76.03% ± 4.22% | 0.8982 ± 0.0029 | 0.9244 |
| **Attacked (25% Label-Flip)** | **73.01% ± 3.49%** | 59.77% ± 6.06% | 95.09% ± 0.88% | 0.7330 ± 0.0456 | 0.9203 |
| **FLARE-X Defended** | **86.41% ± 1.08%** | **93.80% ± 2.36%** | **74.10% ± 5.98%** | **0.8962 ± 0.0064** | **0.9226** |

### Summary: Byzantine-Robust Baselines (`n=10`, 2 Attackers vs. 3 Attackers)
FLARE-X restores **99.55%** of clean accuracy and **100.58%** of clean sensitivity, and delivers higher clinical sensitivity than Coordinate Median (`89.74%`), Trimmed Mean (`89.05%`), and Krum (`87.92%`) with **0 honest exclusions**. Full statistical tables and 128px benchmarks are in [experiments/v2/REPORT.md](experiments/v2/REPORT.md) and [ASSUMPTIONS.md](ASSUMPTIONS.md).

| Method | 2 Attackers (25%): Acc / Sens | 3 Attackers (37.5%): Acc / Sens |
|---|---|---|
| **FedAvg (Attacked)** | 73.01% / 59.77% | 50.62% / 21.69% |
| **Coordinate Median** | 86.60% / 89.74% | 85.37% / 85.05% |
| **Trimmed Mean (`trim=2`)** | 86.49% / 89.05% | 75.66% / 64.49% *(misspecified for 3)* |
| **Krum (`f=2` / `f=3`)** | 86.33% / 87.92% | 85.42% (`f=2`) / 86.32% (`f=3`) · Sens ~88–89% |
| **FLARE-X (Defended)** | **86.41% / 93.80%** | **86.64% / 93.79%** |

> FLARE-X achieves parity with Coordinate Median and Krum on raw test accuracy while prioritizing significantly higher **clinical sensitivity** (93.80% vs. 85.05%–89.74%, fewer missed pneumonia cases) with **0 honest client exclusions** across all 28px and 128px benchmark seeds.

### Reproducing `experiments/v2/`

```bash
# 1. Determinism verification (bit-identical double-run check on seed 42, ~1.5 min CPU)
python scripts/verify_determinism_v2.py

# 2. Multi-seed v2 (n=10) & Dirichlet partition-varying benchmarks (~6-8 min CPU)
python scripts/run_v2_multiseed_benchmarks.py

# 3. Empirical extensions: stateless ablation, drift diagnostics, Byzantine baselines, attacker sweep (~8-10 min CPU)
python scripts/run_v2_p1_experiments.py

# 4. High-resolution 128x128 benchmark (n=5) & 3-attacker baselines
python scripts/run_resolution128_experiments.py
python scripts/run_v2_extensions.py

# 5. Verify every number in experiments/v2/REPORT.md matches raw JSON outputs
python scripts/check_report_vs_json.py
# Reproducibility & production training commands
python scripts/verify_determinism_v2.py           # Bit-identical seed-42 check (~1.5 min CPU)
python scripts/run_v2_multiseed_benchmarks.py     # 10-seed & partition benchmarks (~6-8 min CPU)
python scripts/run_v2_p1_experiments.py           # Ablation, drift diagnostics, baselines, sweep (~8-10 min CPU)
python scripts/check_report_vs_json.py            # Verify REPORT.md numbers against JSONs
python scripts/train_final.py --size 128          # Train 128x128 production model
```

---

## Training Production Models
## Automated Tests

To retrain the high-resolution production checkpoints (`models/final_model_64.pth` or `models/final_model_128.pth`) with early stopping on validation accuracy:
Run all unit and API integration tests (requires `pytest` in your environment):

```bash
# Train 128x128 3-conv model (attack + protection enabled by default, local_epochs=2)
python scripts/train_final.py --size 128 --rounds 50 --patience 8 --seed 42

# Optional flags:
#   --no-attack       Disable simulated attackers
#   --no-protection   Disable PoisonDetector defense
#   --local-epochs 2  Local epochs per hospital round
```

---

## Automated Test Suite

The pytest suite in `backend/tests/` covers all subsystems:

| Test File | What It Validates |
|---|---|
| `backend/tests/test_detector.py` | Cosine math, honest consensus, sign-flip detection, 2-strike permanent exclusion, quorum rule, blended cosine gate vs. MAD telemetry, `28/64/128` FC head layer boundaries |
| `backend/tests/test_fl.py` | `PneumoniaCNN` forward/feature shapes, label-flip & sign-flip attacks, FedAvg aggregation, resolution architecture alignment, same-machine determinism & Table IV tolerance |
| `backend/tests/test_blockchain.py` | Clean ledger verification, tamper detection & restore, empty ledger validity, reset behavior |
| `backend/tests/test_xai_ood.py` | Blank/color/aspect-ratio/minimum-dimension OOD rejections and Grad-CAM generation |
| `backend/tests/test_api.py` | FastAPI `/api/status`, `/api/config`, `/api/samples`, `/api/model-info`, `/api/ledger`, and `409 Conflict` guards |
| `backend/tests/test_predict.py` | `503 Model not loaded` when checkpoint missing or mismatched, non-constant sample predictions |

Run the entire suite (ensure `pytest` is installed in your active Python environment):

```bash
python -m pytest -v
```

---

## Documentation & Design Decisions

- [ASSUMPTIONS.md](ASSUMPTIONS.md) — Architectural assumptions, threat model boundaries, OOD thresholds, and ledger guarantees
- [experiments/v2/REPORT.md](experiments/v2/REPORT.md) — Full reproducibility report, traceability matrix, statistical tests, and drift analysis
Validates detection gates, resolution-specific FC head boundaries, same-machine determinism, blockchain tamper/restore verification, OOD guardrails, Grad-CAM generation, and FastAPI endpoints (`test_detector.py`, `test_fl.py`, `test_blockchain.py`, `test_xai_ood.py`, `test_api.py`, `test_predict.py`).
