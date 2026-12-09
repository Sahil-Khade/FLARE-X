# FLARE-X — Federated Healthcare Security & Audit Platform

**FLARE-X** is a full-stack research and educational platform that simulates privacy-preserving medical image training (**Federated Learning**) across 8 hospitals while defending against corrupted client updates (**poisoning attacks**), logging every decision to a tamper-evident audit ledger, and providing visual explanations (**Grad-CAM**) for chest X-ray predictions.

> [!WARNING]
> **Educational & Research Prototype Disclaimer:** FLARE-X simulates 8 hospital clients using the public `PneumoniaMNIST` benchmark dataset. It is **not a clinically validated diagnostic tool** and must **not** be used for real patient diagnosis or hospital deployment.

![FLARE-X Architecture](docs/images/architecture.png)

---

## 1. What FLARE-X Demonstrates & Main Screens

Hospitals cannot pool raw patient X-rays on a central server due to privacy regulations. **Federated Learning (`FedAvg`)** lets each hospital train locally and share only weight updates. However, standard `FedAvg` trusts every participant equally: in the original V2 benchmark, when 2 of 8 simulated hospitals flipped training labels (`Normal ↔ Pneumonia`), pneumonia detection sensitivity fell from **93.26% to 59.77%** (`28×28`). The corrected partition-enforced benchmark is reported separately below.

FLARE-X combines a blind update-direction defense (`PoisonDetector`), a tamper-evident SHA-256 audit ledger, and an X-ray prediction workspace across **5 interactive web screens**:

| Screen | What It Does |
|---|---|
| **Learn** | Interactive walkthrough of how Federated Learning works, why label-flipping harms accuracy, and how FLARE-X's poisoning detector and 2-strike quarantine help identify and limit malicious client updates. |
| **Simulation** | Launch, pause, step through, or compare live 8-hospital training rounds (`Normal (Clean)`, `Attacked`, `Protected`) over WebSockets. |
| **Predict** | Upload a grayscale chest X-ray (or pick a built-in sample) to run `128×128` Pneumonia vs. Normal prediction, sanity checks (OOD), and Grad-CAM heatmaps. |
| **Ledger** | Inspect every round's audit record fingerprint (`Ganache` local EVM contract or SHA-256 hash-chain fallback) and test **Verify**, **Simulate Tamper**, and **Restore**. |
| **About** | Concise high-level overview of FLARE-X's purpose, architecture, and research scope. |

---

## 2. Quick Start for First-Time Users (Windows PowerShell)

### Prerequisites
- **Windows 10/11** (commands below are for Windows PowerShell)
- **Python 3.10+** (verified on Python `3.12.10`)
- **Node.js v18+** and **npm**
- **Ganache** *(Optional)* on port `8545` — if unavailable, FLARE-X automatically uses its local SHA-256 hash-chain ledger

### Step-by-Step Setup

**1. Clone the repository:**
```powershell
git clone https://github.com/Sahil-Khade/FLARE-X.git
cd FLARE-X
```

**2. Create a Python virtual environment and install dependencies:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```
*(Optional)* Install test tools (`pytest`, `httpx`) or statistical experiment dependencies (`scipy`):
```powershell
pip install -r backend\requirements-dev.txt
pip install -r backend\requirements-research.txt
```

**3. Train the `128×128` prediction checkpoint (first-time setup):**

Pre-trained model weights (`*.pth`) and dataset archives (`*.npz`) are excluded from Git to keep clones lightweight. Running the trainer once automatically downloads `PneumoniaMNIST` into `data\medmnist\` and saves `models\final_model_128.pth` (plus `_meta.json`):
```powershell
python scripts\train_final.py --size 128 --rounds 50 --patience 8 --seed 42
```
> **What to expect before training a checkpoint:** You can still start the app and use **Simulation**, **Learn**, **Ledger**, and **About** immediately. Until a `.pth` checkpoint exists in `models\`, the **Predict** screen (`POST /api/predict` and `GET /api/model-info`) returns **HTTP `503`** with the message `"Model not loaded. Train a checkpoint locally with: python scripts/train_final.py --size 128"`.

**4. Start the backend server (`http://127.0.0.1:8000` | API Docs: `/docs`):**
```powershell
python scripts\start_backend.py
```

**5. Start the frontend in a second PowerShell terminal (`http://127.0.0.1:3000`):**
```powershell
cd frontend
npm install
npm run dev
```
Open **`http://127.0.0.1:3000`** in your browser (`vite.config.ts` proxies `/api` and `/ws` to `127.0.0.1:8000`).

*(Optional)* Start Ganache **before** step 4 if you want on-chain EVM smart-contract logging:
```powershell
npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545
```

### Running a Prediction
- **Web UI:** Open the **Predict** tab, click any built-in sample radiograph, or drag-and-drop a grayscale PNG/JPG X-ray and click **Analyze**.
- **CLI / HTTP:**
  ```powershell
  curl.exe -X POST "http://127.0.0.1:8000/api/predict?alpha=0.5" -F "file=@samples/sample_02.png"
  ```

---

## 3. Two Distinct Training Workflows

FLARE-X intentionally keeps two separate federated workflows so interactive security demos remain fast while the X-ray prediction app uses a higher-capacity model:

| Aspect | Workflow A: Security Simulation (`28×28`) | Workflow B: Inference Model (`128×128`) |
|---|---|---|
| **Purpose** | Fast interactive browser demo & reproducible `v2` poisoning benchmarks | Higher-capacity global checkpoint served by `/api/predict` |
| **Entrypoints** | `backend/app/orchestrator.py` (UI) & `backend/app/fl/runner.py` (benchmarks) | `scripts/train_final.py --size 128` → `models/final_model_128.pth` |
| **Architecture** | `PneumoniaCNN(resolution=28)`: 2 conv blocks (`16 → 32`), `105,346` params (`100,546` FC head) | `PneumoniaCNN(resolution=128)`: 3 conv blocks (`32 → 64 → 128`), `494,274` params (`401,602` FC head) |
| **Dataset Note** | Native `28×28` PneumoniaMNIST `.npz` | `128×128` PneumoniaMNIST `.npz` *(upscaled from the `28×28` source dataset — resizing does not create additional medical image detail)* |
| **Training & Stopping** | `10` rounds, `local_epochs=1`, `partition_seed=445`, no augmentation | Up to `50` rounds, `local_epochs=2`, early stopping on **validation accuracy** (min 10 rounds, patience 8), mild `RandomRotation(-5°, 5°)` |
| **Test Isolation** | `val_loader` per round; `test_loader` evaluated once at run end | `val_loader` selects `best_state_dict`; `test_loader` evaluated once on best checkpoint |

---

## 4. Technical Architecture, Defense & Experiment Details

### Module Isolation & Technology Stack
Inside `backend/app/`, modules have strict import boundaries: `fl/` knows only training and aggregation; `detection/` imports nothing from `fl/` or `blockchain/`; `blockchain/` only records/verifies ledger entries; and `orchestrator.py` coordinates all three.

| Layer | Technology & Key Files |
|---|---|
| **Backend & API** | Python 3.12 (3.10+ compatible), FastAPI, Uvicorn, WebSockets (`/ws`), Pydantic v2 — [`backend/app/main.py`](backend/app/main.py), [`backend/app/orchestrator.py`](backend/app/orchestrator.py) |
| **ML & Federated Engine** | PyTorch, torchvision, NumPy, scikit-learn — [`backend/app/fl/`](backend/app/fl/) |
| **Poisoning Defense** | Head-weighted blended cosine + MAD telemetry + 2-strike quarantine — [`backend/app/detection/detector.py`](backend/app/detection/detector.py) |
| **Audit Ledger** | Solidity `^0.8.19` (`AuditLog.sol`), Web3.py, Ganache / JSON SHA-256 hash-chain — [`backend/app/blockchain/`](backend/app/blockchain/) |
| **XAI & Guardrails** | Pillow, PyTorch Grad-CAM, OOD image sanity checks — [`backend/app/xai/`](backend/app/xai/) |
| **Frontend UI** | React 18, TypeScript 5.4, Vite 5.2, Lucide Icons — [`frontend/src/`](frontend/src/) |

### Federated Learning & Poisoning Defense
- **Local Training (`HospitalClient.train`)**: Each simulated hospital loads global weights $w_t$, runs `Adam(lr=0.001)` with class-weighted `CrossEntropyLoss([1.939, 0.674])`, and returns delta $\Delta w_i = w_i^{(\text{local})} - w_t$ and local sample count $n_i$.
- **Sample-Weighted `FedAvg` (`FLServer.aggregate`)**: Accepted updates are weighted by local dataset size: $w_{t+1} = w_t + \sum_{i \in \mathcal{T}} \frac{n_i}{\sum_{j \in \mathcal{T}} n_j} \Delta w_i$ (requires a quorum of at least **3 accepted clients**). Byzantine baselines (`Coordinate Median`, `Trimmed Mean`, `Krum`) are also implemented in [`backend/app/fl/runner.py`](backend/app/fl/runner.py).
- **Blended Cosine Gate (`PoisonDetector`)**: Computes the coordinate-wise median reference $\Delta w_{\text{med}}$ across client deltas and scores $S_i = 0.70 \cdot \cos(\Delta w_{i,\text{head}}, \Delta w_{\text{med,head}}) + 0.30 \cdot \cos(\Delta w_i, \Delta w_{\text{med}})$ using exact `fc1 + fc2` layer boundaries (`100,546` params at 28/64 px; `401,602` at 128 px). Rejects updates when $S_i < -0.10$ (rounds 1–2) or $S_i < 0.00$ (round 3+), capped at 3 rejections/round. MAD robust Z-score and `norm_ratio` are logged as non-gating telemetry.
- **2-Strike Permanent Quarantine**: Trust starts at `100` (`-30` on reject, `+10` on accept). Reaching `< 50` trust or `K=2` rejections inside a sliding `M=3` round window permanently excludes the client.

![FLARE-X vs Byzantine-Robust Baselines](docs/images/benchmark_comparison.png)

### Original V2 Benchmark (`n=10` Seeds `42–51`, Fixed `partition_seed=445`, 10 Rounds, `28×28`, 25% Label-Flip)

| Scenario | Test Accuracy | Pneumonia Sensitivity | Specificity | Honest Exclusions |
|---|:---:|:---:|:---:|:---:|
| **Clean Baseline (`FedAvg`)** | **86.80% ± 0.46%** | 93.26% ± 2.11% | 76.03% ± 4.22% | — |
| **Attacked (`FedAvg`, no defense)** | 73.01% ± 3.49% | **59.77% ± 6.06%** | 95.09% ± 0.88% | — |
| **FLARE-X Defended (`PoisonDetector`)** | **86.41% ± 1.08%** | **93.80% ± 2.36%** | 74.10% ± 5.98% | **0 / 10 seeds** |

### Corrected 10-Seed Partition-Enforced Benchmark (`n=10` Seeds `42–51`, `partition_seed=seed`, `enforce_floor=True`)

In the legacy V2 partition-varying sweep, 7 of 10 seeds silently violated minimum hospital size (`>= 200`) or minority-class (`>= 18%`) constraints. The corrected protocol (`enforce_floor=True`) enforces valid non-IID partitions across all 10 seeds (`42–51`, `30` runs total under `25%` `label_flip` poisoning) and is reported separately in [`experiments/corrected_partition/FINAL_10_SEED_BENCHMARK_REPORT.md`](experiments/corrected_partition/FINAL_10_SEED_BENCHMARK_REPORT.md) with raw outputs in [`experiments/corrected_partition/multiseed_partition_enforced.json`](experiments/corrected_partition/multiseed_partition_enforced.json).

Across `200` malicious client-round submissions (`10` seeds × `2` attackers × `10` rounds) in the defended runs, **`82.00%` (`164 / 200`) is the combined system-level blocking rate—not the detector's standalone rejection rate**:
- **Active detector rejections:** `40 / 200` (`20.00%`)
- **Prior-quarantine exclusions:** `124 / 200` (`62.00%`)
- **Combined system-level blocking:** `164 / 200` (`82.00%`)
- **Malicious submissions admitted:** `36 / 200` (`18.00%`)

This reduces the impact of the tested label-flipping attack (`17 / 20` malicious clients permanently quarantined and `0 / 60` permanent honest quarantines), though it does **not** guarantee stopping every attacker: small-sample intermittent attackers spaced beyond the `M=3`-round sliding window evaded permanent quarantine on Seeds `47` and `48`, and `1` transient single-round false-positive rejection occurred on Seed `46` Round `9`.

| Scenario (Corrected `enforce_floor=True`) | Test Accuracy | Pneumonia Sensitivity | Specificity | F1-Score (`0–1`) |
|---|:---:|:---:|:---:|:---:|
| **Clean Baseline (`FedAvg`)** | **86.67% ± 0.65%** | 94.28% ± 1.21% | 73.97% ± 3.05% | 0.8984 ± 0.0043 |
| **Attacked (`FedAvg`, no defense)** | 72.44% ± 14.02% | **59.87% ± 25.06%** | 93.38% ± 4.73% | 0.7004 ± 0.2030 |
| **FLARE-X Defended (`PoisonDetector`)** | **86.36% ± 0.40%** | **93.85% ± 3.28%** | 73.89% ± 6.09% | 0.8958 ± 0.0030 |

> Complete V2 tables, statistical tests, and partitioning diagnostics live in [experiments/v2/REPORT.md](experiments/v2/REPORT.md), [docs/PARTITION_DIAGNOSTIC.md](docs/PARTITION_DIAGNOSTIC.md), and [experiments/corrected_partition/FINAL_10_SEED_BENCHMARK_REPORT.md](experiments/corrected_partition/FINAL_10_SEED_BENCHMARK_REPORT.md).

### Dataset, Guardrails & Grad-CAM Explanation
- **Dataset (`PneumoniaMNIST`)**: `4,708` training images (`1,214` Normal, `3,494` Pneumonia), `524` validation images, and `624` test images ([loader.py](backend/app/data/loader.py)), normalized identically to `[-1, 1]` for both training and inference.
- **OOD Sanity Checks**: Rejects corrupt files, uploads `> 10 MB` (`413`), dimensions `< 32 px`, aspect ratio `< 0.4` or `> 2.5`, blank images (`std < 8`), and strongly colored images (`mean channel diff > 20` across non-grayscale formats). Predictions under `70%` confidence are flagged as **uncertain**.
- **Grad-CAM Visual Heatmaps**: Computes gradient-weighted activations from convolutional layers to highlight image regions that most influenced the model's score. This provides an **approximate visual indication** of model attention only—it is **not** anatomical segmentation and does **not** prove clinical pathology.

![Prediction & Grad-CAM Showcase](docs/images/xai_gradcam_showcase.png)

### Reproducing Benchmark Experiments (Advanced)
```powershell
python scripts\verify_determinism_v2.py
python scripts\run_v2_multiseed_benchmarks.py
python scripts\run_v2_p1_experiments.py
# Corrected 10-seed partition check & full benchmark (writes to experiments/corrected_partition/multiseed_partition_enforced.json)
python scripts\run_partition_corrected.py --check-only
python scripts/run_partition_corrected.py --run-benchmark
python scripts\check_report_vs_json.py
```

---

## 5. API Reference & Testing

### Key Backend Endpoints

| Method & Path | Purpose | Errors / Notes |
|---|---|---|
| `GET /health`, `/api/health` | Runtime health (`model_loaded`, `inference_resolution`, `blockchain_mode`) | Always `200 OK` |
| `WS /ws` | Streams live round telemetry (`round_started` … `run_completed`) | Optional JSON `pause` / `resume` / `stop` |
| `POST /api/start`, `/pause`, `/resume`, `/step`, `/stop`, `/reset` | Control federated simulation runs | `409` conflict, `422` invalid `RunConfig` |
| `GET /api/status`, `/api/config` | Current run state, active checkpoint metadata, scenario presets | — |
| `GET /api/ledger`, `/verify`; `POST /tamper`, `/restore`, `/reset` | Inspect ledger entries and run tamper-detection demo | `422` invalid index/limit |
| `GET /api/model-info`, `/api/samples`, `/api/samples/download` | Active checkpoint metadata and built-in sample PNGs/ZIP | `503` if no checkpoint loaded |
| `POST /api/predict`, `/api/predict/sample/{sample_id}` | Inference (`?alpha=0..1`) + OOD checks + Grad-CAM overlay | `400` empty/path, `413` >10 MB, `503` no model |
| `GET /api/results`, `/api/results/{scenario}/csv`, `/replay` | Aggregated metrics and CSV/replay exports | `400` invalid scenario, `404` missing |

### Running Tests & Frontend Build
Install dev dependencies (`pip install -r backend\requirements-dev.txt`) and run `pytest` (if no `.pth` checkpoint exists on a clean clone, prediction tests automatically train a temporary `tmp_path` test fixture so every assertion still executes):
```powershell
python -m pytest -v
```
Type-check and build the React frontend:
```powershell
cd frontend
npm run build
```

---

## 6. Scope, Limitations & Future Improvements

**Current Limitations:**
- **Simulated topology**: All 8 hospitals run sequentially on a single machine with no asynchronous network latency or client dropouts.
- **Not clinically validated**: Trained on public `PneumoniaMNIST` pediatric data (`128×128` images are upscaled from `28×28` source scans and add no new medical detail).
- **Threat scope**: The corrected 10-seed benchmark evaluates `25%` (`2/8`) label-flipping poisoning only (sign-flipping is supported by `PoisonDetector` and exercised separately in unit tests/interactive simulation, not in the corrected 10-seed benchmark). Targeted backdoors, adaptive evasion, and `>= 50%` malicious majority (median breakdown point) remain outside scope.
- **Local prototype access**: FastAPI endpoints have no user authentication/RBAC and are intended for local `127.0.0.1` demonstration.

**Future Improvements:**
- Add JWT/mTLS authentication for multi-host federated transport and evaluation under differential privacy (`Opacus`).
- Evaluate targeted backdoor and adaptive evasion defenses on native full-resolution chest radiograph datasets with radiologist-reviewed annotations.
