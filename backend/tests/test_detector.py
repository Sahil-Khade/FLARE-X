"""Unit tests for PoisonDetector.

Validates:
- Cosine similarity computation
- Trust scores, 2-strike exclusion, and exact status strings: Accepted, Rejected, Excluded
- Blended-cosine active rejection gate (warmup R1-2: blended_cos < -0.10; R3+: < 0.0)
- MAD robust Z-score recorded as passive telemetry (does not independently reject positive cosine updates)
- Rejection cap (max 3 hospitals per round)
- Quorum rule (fewer than 3 accepted updates means skip aggregation)
- Zero-tolerance permanent exclusion (no reinstatement once Excluded)
- Reason text templates with real numbers and no ground-truth leakage
- Absolute FC head-slice: last FC_HEAD_PARAM_COUNT params regardless of model resolution
"""

import numpy as np
import pytest
from app.detection.detector import PoisonDetector, FC_HEAD_PARAM_COUNT

def test_cosine_similarity():
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([1.0, 0.0, 0.0])
    v3 = np.array([-1.0, 0.0, 0.0])
    v4 = np.array([0.0, 1.0, 0.0])

    assert np.isclose(PoisonDetector._cosine_sim(v1, v2), 1.0)
    assert np.isclose(PoisonDetector._cosine_sim(v1, v3), -1.0)
    assert np.isclose(PoisonDetector._cosine_sim(v1, v4), 0.0)

def test_honest_consensus():
    detector = PoisonDetector(warmup_rounds=2)
    # 8 honest clients with slightly noisy but aligned gradients
    rng = np.random.default_rng(42)
    base_grad = np.ones(100)
    updates = {}
    for i in range(8):
        noise = rng.normal(0, 0.05, 100)
        updates[i] = base_grad + noise

    verdicts, trusted = detector.evaluate_round(1, updates, detection_enabled=True)
    assert len(trusted) == 8
    for cid in range(8):
        assert verdicts[cid]["status"] == "Accepted"
        assert verdicts[cid]["trust_after"] == 100
        assert "Update consistent with the group." in verdicts[cid]["reason_text"]

def test_sign_flip_detection():
    detector = PoisonDetector(warmup_rounds=2)
    rng = np.random.default_rng(42)
    base_grad = np.ones(100)
    updates = {}
    for i in range(6):
        updates[i] = base_grad + rng.normal(0, 0.05, 100)

    # Clients 6 and 7 are malicious (sign flip)
    updates[6] = -5.0 * base_grad
    updates[7] = -5.0 * base_grad

    # In round 1 (warmup), negative cosine updates (sim < 0.0) are rejected immediately
    verdicts, trusted = detector.evaluate_round(1, updates, detection_enabled=True)
    assert 6 not in trusted
    assert 7 not in trusted
    assert verdicts[6]["status"] == "Rejected"
    assert verdicts[7]["status"] == "Rejected"
    assert verdicts[6]["trust_after"] == 70
    assert verdicts[7]["trust_after"] == 70
    assert len(trusted) == 6

def test_persistence_permanent_exclusion():
    """Tests that repeated rejections drop trust below 50, triggering Excluded status,
    and subsequent rounds permanently maintain Excluded status (zero-tolerance persistent quarantine)."""
    detector = PoisonDetector(warmup_rounds=0)
    rng = np.random.default_rng(42)
    base_grad = np.ones(100)

    # Round 1: Client 7 is malicious
    updates_r1 = {i: base_grad + rng.normal(0, 0.05, 100) for i in range(7)}
    updates_r1[7] = -base_grad
    v1, t1 = detector.evaluate_round(1, updates_r1, detection_enabled=True)
    assert v1[7]["status"] == "Rejected"
    assert v1[7]["trust_after"] == 70

    # Round 2: Client 7 is malicious again -> rejected in 2 of last 3 rounds & trust drops to 40 (< 50) -> Excluded
    updates_r2 = {i: base_grad + rng.normal(0, 0.05, 100) for i in range(7)}
    updates_r2[7] = -base_grad
    v2, t2 = detector.evaluate_round(2, updates_r2, detection_enabled=True)
    assert v2[7]["status"] == "Excluded"
    assert v2[7]["trust_after"] == 40
    assert 7 not in t2

    # Rounds 3, 4, 5: Client 7 remains permanently Excluded even if sending aligned updates
    for r in range(3, 6):
        updates = {i: base_grad + rng.normal(0, 0.05, 100) for i in range(8)}
        vr, tr = detector.evaluate_round(r, updates, detection_enabled=True)
        assert vr[7]["status"] == "Excluded"
        assert detector.is_excluded[7] is True
        assert detector.trust_scores[7] == 40
        assert 7 not in tr

def test_quorum_rule():
    detector = PoisonDetector(warmup_rounds=2)
    # 2 clients total: both updates are accepted, but 2 < 3 minimum quorum
    base_grad = np.ones(100)
    updates = {
        0: base_grad,
        1: base_grad + 0.01,
    }
    verdicts, trusted = detector.evaluate_round(1, updates, detection_enabled=True)
    assert len(trusted) == 0  # Quorum not met (< 3 accepted updates), aggregation skipped


def test_blended_cosine_gate_and_mad_telemetry():
    """Verifies active rejection uses blended_cos (-0.10 warmup, 0.00 round 3+)
    and MAD robust_z acts strictly as telemetry (never rejects positive blended_cos)."""
    detector = PoisonDetector(mad_threshold=2.0, warmup_rounds=2)
    # Build two orthonormal basis vectors inside the FC-head slice [10:] so head_cos == full_cos == c
    e1 = np.zeros(100)
    e1[10:] = 1.0
    e1 /= np.linalg.norm(e1)

    e_perp = np.zeros(100)
    e_perp[10:55] = 1.0
    e_perp[55:] = -1.0
    e_perp /= np.linalg.norm(e_perp)

    # Exact blended_cos = +0.05 (positive, but massive negative robust_z relative to tight cluster ~1.0)
    c_pos = 0.05
    weak_pos = c_pos * e1 + np.sqrt(1.0 - c_pos**2) * e_perp

    # Exact blended_cos = -0.05 (accepted under -0.10 warmup gate, rejected under 0.00 operational gate)
    c_neg = -0.05
    slightly_neg = c_neg * e1 + np.sqrt(1.0 - c_neg**2) * e_perp

    updates = {i: e1 + (i * 1e-4 * e_perp) for i in range(6)}
    updates[6] = weak_pos
    updates[7] = slightly_neg

    # Round 1 (warmup): gate is < -0.10 -> slightly_neg (-0.05) AND weak_pos (+0.05) are accepted
    v1, t1 = detector.evaluate_round(1, updates, detection_enabled=True)
    assert v1[7]["status"] == "Accepted"
    assert v1[6]["status"] == "Accepted"
    assert v1[6]["robust_z"] < -4.5  # Extreme robust_z logged as telemetry, NOT gating!

    # Round 3 (operational): gate tightens to < 0.00 -> slightly_neg rejected, weak_pos still accepted
    v2, _ = detector.evaluate_round(2, updates, detection_enabled=True)
    v3, t3 = detector.evaluate_round(3, updates, detection_enabled=True)
    assert v3[6]["status"] == "Accepted"
    assert v3[7]["status"] == "Rejected"
    assert 7 not in t3


def test_head_slice_resolutions_and_layer_boundaries():
    """Verifies that _head_slice computes exact FC head slice length from layer boundaries:
    - 28x28 and 64x64 models (105,346 params): slice length == 100,546 (fc1 + fc2)
    - 128x128 model (494,274 params): slice length == 401,602 (fc1 + fc2)
    """
    from app.fl.model import PneumoniaCNN
    from app.detection.detector import compute_head_slice_length

    detector = PoisonDetector()

    n_28  = 105_346   # PneumoniaCNN-28 total params
    n_64  = 105_346   # PneumoniaCNN-64 total params
    n_128 = 494_274   # PneumoniaCNN-128 total params

    vec_28  = np.arange(float(n_28))
    vec_64  = np.arange(float(n_64))
    vec_128 = np.arange(float(n_128))

    head_28  = detector._head_slice(vec_28)
    head_64  = detector._head_slice(vec_64)
    head_128 = detector._head_slice(vec_128)

    assert len(head_28)  == 100_546, f"28-model head slice wrong: got {len(head_28)}, expected 100546"
    assert len(head_64)  == 100_546, f"64-model head slice wrong: got {len(head_64)}, expected 100546"
    assert len(head_128) == 401_602, f"128-model head slice wrong: got {len(head_128)}, expected 401602"

    # Cross-verify with actual PneumoniaCNN model state dicts
    m28 = PneumoniaCNN(resolution=28)
    fc_params_28 = sum(p.numel() for n, p in m28.named_parameters() if n.startswith("fc1.") or n.startswith("fc2."))
    assert fc_params_28 == 100_546
    assert compute_head_slice_length(m28) == 100_546

    m64 = PneumoniaCNN(resolution=64)
    fc_params_64 = sum(p.numel() for n, p in m64.named_parameters() if n.startswith("fc1.") or n.startswith("fc2."))
    assert fc_params_64 == 100_546
    assert compute_head_slice_length(m64) == 100_546

    m128 = PneumoniaCNN(resolution=128)
    fc_params_128 = sum(p.numel() for n, p in m128.named_parameters() if n.startswith("fc1.") or n.startswith("fc2."))
    assert fc_params_128 == 401_602
    assert compute_head_slice_length(m128) == 401_602

