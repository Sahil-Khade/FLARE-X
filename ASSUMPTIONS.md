# FLARE-X: Project Assumptions & Design Decisions

This document records the architectural assumptions, implementation interpretations, and design parameters established per the specification prompt.

---

### 1. Dataset & Resolution
- **Dataset**: MedMNIST v2 PneumoniaMNIST (pediatric chest radiographs, binary classification: Normal vs. Pneumonia).
- **Demo Resolution**: 28x28 grayscale images are used for the 10-round interactive live simulation to ensure near-instantaneous client training in the browser.
- **Production Models**: Higher-resolution models trained via `scripts/train_final.py` (also enforcing the `>= 3` accepted-client quorum) and stored in `models/`:
  - `final_model_64.pth` (64x64 2-conv CNN, 105,346 params, validation accuracy 96.37%, test accuracy 85.10%, best round 30).
  - `final_model_128.pth` (128x128 3-conv CNN, 494,274 params, validation accuracy 96.56%, test accuracy 89.42%, sensitivity 97.44%, best round 9).
  - The inference engine (`/api/predict`) dynamically selects the highest validation accuracy checkpoint and verifies architecture alignment (`conv3` presence for 128x128 vs 2-conv for 28x28/64x64) before loading.

---

### 2. Partitioning & Clients
- **Federated Hospitals**: 8 simulated clinical sites (H1 through H8).
- **Data Distribution**: Non-IID Dirichlet distribution with concentration parameter alpha = 2.0, ensuring each hospital receives a realistic class imbalance while maintaining a minimum of 200 training examples per node.

---

### 3. Threat Model & Detection
- **Adversarial Setup**: Hospitals H4 (client 3) and H8 (client 7) act as compromised nodes in attacked and defended scenarios.
- **Attack Vector**: Label-flipping is the primary active attack mode; sign-flipping updates are supported in configuration.
- **Detector Consensus**:
  - Distance metric: Coordinate-wise median delta vector across all clients as the honest consensus reference.
  - Anomaly scoring: Head-Weighted Cosine Similarity combining the FC classification subnet and full parameter vector (`blended_cos = 0.70 * head_cos + 0.30 * full_cos`). The FC head slice is computed dynamically from exact `fc1 + fc2` layer boundaries (`compute_head_slice_length`: `100,546` params for `28x28`/`64x64` out of `105,346` total, and `401,602` params for `128x128` out of `494,274` total), ensuring the slice isolates `fc1+fc2` across all resolutions without bleeding into convolutional layers.
  - Robust Z-score: MAD-scaled Z-score computed on blended cosine for telemetry and UI visualization.
  - Rejection gating:
    - Warm-up (rounds 1 and 2): updates rejected if `blended_cos < -0.10`.
    - Round 3 onward: updates rejected if `blended_cos < 0.0` (honest non-IID updates maintain positive head cosine; label-flipping attackers invert head direction).
  - Cap: At most 3 updates are rejected in any single round (prioritizing lowest cosine similarity).
  - Quorum: Aggregation requires at least 3 accepted hospital updates.
  - Ground Truth Isolation: The detector receives zero information regarding client identities or adversarial status during evaluation. Ground truth is used strictly for post-run reporting.

---

### 4. Persistence & Trust Scoring
- **Trust Parameters**: Initialized at 100 points for all hospitals.
- **Penalties & Rewards**: Rejection deducts 30 points; acceptance restores 10 points (capped at 100).
- **2-Strike Exclusion Condition**: A hospital is excluded if its trust drops below 50 OR if it was rejected in `K=2` of the last `M=3` rounds. Because initial trust is 100 and each rejection deducts 30, two consecutive rejections yield `100 -> 70 -> 40 (< 50)`, enforcing an intentional 2-strike quarantine before late-round model convergence masks label-flip updates.
- **Permanent Quarantine (Zero-Tolerance Policy)**: Once excluded, a hospital remains permanently quarantined for the remainder of the session (`status = "Excluded"`). Its updates are evaluated for telemetry but are strictly excluded from FedAvg aggregation, and its trust score is frozen. Reinstatement is disabled.

---

### 5. Audit Ledger & Verification
- **Smart Contract (Ganache Mode)**: `AuditLog.sol` (compiled with solc `0.8.19`, EVM target `paris`) deployed to a local Ganache EVM development node (`http://127.0.0.1:8545`). Note that this is a local development EVM chain for audit-trail prototyping rather than a decentralized public Ethereum network.
- **On-Chain Data**: Only canonical SHA-256 record hashes, round numbers, hospital identifiers, and status codes are stored on-chain. Model weights and raw medical images are never placed on-chain.
- **Fallback (Simulated Local Ledger)**: When Ganache is not running, the system automatically falls back to a locally persisted SHA-256 hash-chain JSON ledger (`mock_ledger.json`) — a simulated tamper-evident ledger, not Ethereum.
- **Tampering Demonstration**: The tamper endpoint modifies only the local client copy, causing cryptographic verification against Ganache (or the local hash-chain fallback) to fail until restored.

---

### 6. Clinical Inference, Guardrails & XAI
- **Model Loading**: If the trained checkpoint is missing or mismatched in architecture/resolution, `/api/predict` returns HTTP 503 (`"Model not loaded"`). It never predicts using uninitialized weights or mismatched architectures.
- **OOD Guardrails**: Lightweight image sanity checks (minimum dimension >= 32px, aspect ratio 0.4 - 2.5, grayscale variance std >= 8, color divergence <= 20/255).
- **Confidence Alerts**: Soft warning banner (`"Uncertain, interpret with caution"`) is displayed for predictions where maximum probability `< 0.70`.
- **Grad-CAM Saliency**: Overlay heatmaps and `analyze_cam_zones` (a uniform 3x2 rectangular spatial grid summary) provide coarse visual saliency heuristics only and do not perform anatomical lung segmentation or clinical lesion localization.
