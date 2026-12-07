# FLARE-X — Federated Healthcare Security & Audit Platform

**Privacy-preserving federated learning for pneumonia detection with blind poisoning defense, tamper-evident audit logging, and explainable clinical inference.**

Eight simulated hospitals collaboratively train a PyTorch pneumonia classifier (**PneumoniaMNIST**) without sharing patient X-rays. When compromised hospitals attempt **label-flipping** or **sign-flipping** attacks, FLARE-X isolates and permanently quarantines them while sealing every verdict into a local **Ganache EVM smart contract** or **SHA-256 hash-chain ledger**.

![FLARE-X Architecture](docs/images/architecture.png)

---

## Core Engineering Highlights

- **Head-Weighted Blended Cosine Defense (`PoisonDetector`)**: Label-flipping inverts the classification head (`fc1 + fc2`) while convolutional layers stay partially aligned. Scoring `0.70 · cos(FC_head) + 0.30 · cos(Full)` against the coordinate-wise median delta isolates attackers without access to ground-truth labels.
- **2-Strike Permanent Quarantine**: Rejections deduct 30 trust points (`100 → 70 → 40 < 50`, or `K=2` of `M=3` rounds), stopping late-round score drift where stateless filters fail (`1/160` late-round attacker admissions vs. `64/160` stateless) with **0 false exclusions of honest hospitals**.
- **Tamper-Evident Audit Trail**: Logs canonical SHA-256 verdict fingerprints to `AuditLog.sol` on local Ganache (or automatic SHA-256 hash-chain fallback), with live tamper/verify/restore demonstrations.
- **Clean Architecture & Reproducibility**: Strict separation across `fl/`, `detection/`, and `blockchain/` coordinated solely by `orchestrator.py`, plus bit-identical same-machine determinism via `runner.py`.

---

## Key Results (`n=10` Seeds, 25% Label-Flip Attack)

![FLARE-X vs Byzantine-Robust Baselines](docs/images/benchmark_comparison.png)

| Scenario | Test Accuracy | Clinical Sensitivity | Honest Exclusions |
|---|:---:|:---:|:---:|
| **Clean Baseline** | **86.80% ± 0.46%** | 93.26% ± 2.11% | — |
| **Attacked (`FedAvg`, no defense)** | 73.01% ± 3.49% | **59.77% ± 6.06%** *(collapsed)* | — |
| **FLARE-X Defended** | **86.41% ± 1.08%** | **93.80% ± 2.36%** *(restored)* | **0 / 10 seeds** |

> Outperforms `Coordinate Median` (`89.74%`), `Trimmed Mean` (`89.05%`), and `Krum` (`87.92%`) on clinical sensitivity (fewer missed pneumonia cases) across both 2-attacker and 3-attacker benchmarks. See [experiments/v2/REPORT.md](experiments/v2/REPORT.md) for full statistical tests.

---

## Clinical Inference, Guardrails & XAI

![Clinical Inference & Grad-CAM Showcase](docs/images/xai_gradcam_showcase.png)

- **Active 128×128 3-Conv `PneumoniaCNN`** (`final_model_128.pth`): **96.56% validation / 89.42% test accuracy** and **97.44% sensitivity**, with fail-closed HTTP `503` loading checks.
- **OOD Guardrails & Grad-CAM**: Rejects corrupt, tiny (`< 32px`), extreme aspect-ratio, blank, or color images; flags predictions `< 70%` confidence; and overlays PyTorch Grad-CAM saliency maps.

---

## Quickstart

**Prerequisites**: Python 3.10+ (tested 3.12), Node.js v18+, optional Ganache (`port 8545`).

```bash
# 1. Clone & install backend
git clone https://github.com/Sahil-Khade/FLARE-X.git
cd FLARE-X
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Start FastAPI + WebSocket backend (http://127.0.0.1:8000/docs)
python scripts/start_backend.py
```

```bash
# 3. Start React + TypeScript + Vite UI (http://127.0.0.1:3000)
cd frontend && npm install && npm run dev
```

*(Optional)* Start Ganache before the backend for on-chain EVM logging: `npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545`.

---

## Tech Stack & Repository Map

| Layer | Stack & Key Paths |
|---|---|
| **Backend & FL Engine** | FastAPI, WebSockets (`/ws`), PyTorch, NumPy, scikit-learn — [`backend/app/`](backend/app/) |
| **Frontend UI** | React 18, TypeScript, Vite (5 tabs: Learn, Simulation, Predict, Ledger, About) — [`frontend/src/`](frontend/src/) |
| **Audit Ledger** | Solidity (`AuditLog.sol`), Web3.py, Ganache / SHA-256 hash-chain — [`backend/app/blockchain/`](backend/app/blockchain/) |
| **Tests & Experiments** | Pytest (`python -m pytest -v`) — [`backend/tests/`](backend/tests/) · Benchmarks — [`experiments/v2/`](experiments/v2/) · Design specs — [ASSUMPTIONS.md](ASSUMPTIONS.md) |
