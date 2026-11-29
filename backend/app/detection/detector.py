"""Poisoning attack detection engine using Head-Weighted Blended Cosine Thresholding
(active rejection gate), MAD-scaled Robust Z-Score (statistical telemetry),
Trust Scores, and Zero-Tolerance Permanent Quarantine.

Key design decision:
  Label-flip attacks manifest STRONGEST in the classification head (fc1 + fc2 layers).
  Convolutional layers learn generic visual features and stay partially aligned even for
  label-flipping attackers, diluting the full-vector cosine similarity signal.

  We therefore compute a HEAD-WEIGHTED cosine:
    head_cos   = cosine(delta_head_i,  median_delta_head)   # last FC layers only
    full_cos   = cosine(delta_full_i,  median_delta_full)   # entire parameter vector
    blended    = HEAD_WEIGHT * head_cos + (1 - HEAD_WEIGHT) * full_cos

  The FC head is identified by an absolute parameter count (FC_HEAD_PARAM_COUNT = 100,546)
  corresponding to fc1.weight + fc1.bias + fc2.weight + fc2.bias.  Using an absolute count
  — rather than a fraction — ensures the slice targets only FC layers for every PneumoniaCNN
  resolution (28, 64, 128); a fraction-based slice bleeds into conv3 for the 128-resolution model.
  Active rejection gate:
    - Warm-up (rounds 1-2): blended_cos < -0.10
    - Round 3 onward:       blended_cos < 0.00
  MAD Robust Z-score is computed alongside norm ratio as passive statistical telemetry
  for UI and audit log inspection; it does not directly decide rejection.

Imports NOTHING from blockchain/ or fl/ to enforce strict separation of concerns.
The detector never receives ground-truth labels about which clients are malicious.
"""

import collections
import hashlib
import math
import numpy as np
from typing import Dict, List, Optional, Tuple


def compute_update_hash(update_vector: np.ndarray) -> str:
    """Computes deterministic SHA-256 hex digest of the model update array bytes."""
    data = update_vector.astype(np.float32).tobytes()
    return hashlib.sha256(data).hexdigest()


# Absolute parameter count of the FC decision subnet (fc1.weight + fc1.bias + fc2.weight + fc2.bias).
# PneumoniaCNN-28/64: 512*196 + 512 + 2*512 + 2 = 100,352 + 512 + 1,024 + 2 = 101,890? No —
# actual from param count: total 28-model = 105,346; conv1+conv2 = 4,800 → FC = 100,546 params.
# For the 128-resolution model (3 conv blocks, total 494,274): conv1+conv2+conv3 = 393,728
# → FC layers are still the same (100,546 params).
# Using an ABSOLUTE param count avoids the head slice bleeding into conv3 for the 128 model.
# If the architecture changes again update this constant and the companion test.
FC_HEAD_PARAM_COUNT: int = 100_546    # number of tail params belonging to fc1+fc2 (all resolutions)
HEAD_WEIGHT: float = 0.70             # weight given to head cosine vs full cosine (0.30)

# Kept for backward-compatibility with any external code that imports the old name.
HEAD_PARAM_FRACTION: float = FC_HEAD_PARAM_COUNT / 105_346   # ≈ 0.9545 (28-model fraction)


class PoisonDetector:
    """Detects and excludes adversarial updates in federated learning."""

    def __init__(
        self,
        mad_threshold: float = 4.50,
        warmup_rounds: int = 2,
        persistence_k: int = 2,
        persistence_m: int = 3,
        head_param_count: int = FC_HEAD_PARAM_COUNT,
        head_weight: float = HEAD_WEIGHT,
    ):
        self.mad_threshold = mad_threshold  # Advisory telemetry reference; rejection uses blended_cos thresholds
        self.warmup_rounds = warmup_rounds
        self.persistence_k = persistence_k
        self.persistence_m = persistence_m
        self.head_param_count = head_param_count   # absolute param count — safe for all PneumoniaCNN resolutions
        self.head_weight = head_weight

        # Trust score: starts at 100
        self.trust_scores: Dict[int, int] = collections.defaultdict(lambda: 100)

        # Exclusion state: client_id -> bool
        self.is_excluded: Dict[int, bool] = collections.defaultdict(lambda: False)

        # Flag history over last persistence_m rounds: client_id -> deque of bools (maxlen=persistence_m)
        self.rejection_history: Dict[int, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=self.persistence_m)
        )

        self.verdicts_history: List[Dict[int, Dict]] = []

    def reset(self):
        """Reset internal history for a new run."""
        self.trust_scores.clear()
        self.is_excluded.clear()
        self.rejection_history.clear()
        self.verdicts_history.clear()

    @staticmethod
    def _cosine_sim(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-9) -> float:
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < eps or norm2 < eps:
            return 0.0
        return float(np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0))

    def _head_slice(self, vec: np.ndarray) -> np.ndarray:
        """Returns the tail slice of vec corresponding to the FC decision subnet.

        Uses an absolute parameter count (FC_HEAD_PARAM_COUNT) rather than a fraction
        so that the slice always targets fc1+fc2 layers regardless of the model resolution.
        For PneumoniaCNN-28/64 (105,346 params): head = last 100,546 params.
        For PneumoniaCNN-128 (494,274 params):   head = last 100,546 params.
        A fraction-based slice would bleed into conv3 for the 128-resolution model.
        If vec is shorter than head_param_count (e.g. a custom tiny model), falls back to
        the full vector rather than raising an error.
        """
        n = len(vec)
        head_start = max(0, n - self.head_param_count)
        return vec[head_start:]

    def _blended_cosine(
        self,
        delta_i: np.ndarray,
        median_delta: np.ndarray,
    ) -> tuple:
        """Returns (blended_cos, head_cos, full_cos).

        blended_cos = HEAD_WEIGHT * head_cos + (1 - HEAD_WEIGHT) * full_cos
        """
        full_cos = self._cosine_sim(delta_i, median_delta)
        head_i = self._head_slice(delta_i)
        head_median = self._head_slice(median_delta)
        head_cos = self._cosine_sim(head_i, head_median)
        blended = self.head_weight * head_cos + (1.0 - self.head_weight) * full_cos
        blended = float(np.clip(blended, -1.0, 1.0))
        return round(blended, 4), round(head_cos, 4), round(full_cos, 4)

    def evaluate_round(
        self,
        round_no: int,
        client_updates: Dict[int, np.ndarray],
        detection_enabled: bool = True,
        run_id: str = "demo",
    ) -> Tuple[Dict[int, Dict], List[int]]:
        """Evaluates client updates for poisoning anomalies.

        Mathematical steps per round:
          delta_i       = local_weights_i - global_weights  (1D flattened update)
          median_delta  = coordinate-wise median of all deltas
          head_cos_i    = cosine(delta_i[head:], median_delta[head:])   # FC subnet only
          full_cos_i    = cosine(delta_i, median_delta)                 # whole vector
          blended_cos_i = 0.70 * head_cos_i + 0.30 * full_cos_i
          robust_z_i    = (blended_cos_i - median(blended_cos)) / (1.4826 * MAD + 1e-8)

        Active rejection gate (blended_cos is the sole gating signal; robust_z is telemetry only):
          - Warm-up (rounds 1-2): reject only if blended_cos_i < -0.10
            (allows a little noise in early rounds before model converges)
          - Round 3 onward: reject if blended_cos_i < 0.0
            (honest non-IID clients maintain positive head cosine; only
             label-flipping attackers invert the FC head direction)
          - Hard safety cap: reject at most 3 hospitals per round (lowest cos first)

        Trust score & Permanent Exclusion (2-strike quarantine policy):
          - Starts at 100
          - Rejected: -30; Accepted: +10 (cap 100)
          - Excluded when trust < 50 OR rejected in >= persistence_k (2) of last persistence_m (3) rounds
            (note: two consecutive rejections give 100 -> 70 -> 40 < 50, triggering exclusion immediately)
          - Once Excluded, updates remain permanently quarantined and trust is frozen for the session (no reinstatement)
          - Quorum: fewer than 3 accepted updates means skip aggregation (empty trusted_ids)

        Returns:
            verdicts: Dict mapping client_id to decision record dictionary.
            trusted_client_ids: List of client IDs accepted for aggregation.
        """
        cids = sorted(list(client_updates.keys()))
        if not cids:
            return {}, []

        # 1. Coordinate-wise median of all deltas
        update_matrix = np.stack([client_updates[cid] for cid in cids], axis=0)
        median_delta = np.median(update_matrix, axis=0)

        # 2. Norms
        norms = {cid: float(np.linalg.norm(client_updates[cid])) for cid in cids}
        median_norm = float(np.median(list(norms.values()))) + 1e-8

        # 3. Head-weighted cosine similarity
        #    blended_cos = 0.70 * head_cos + 0.30 * full_cos
        #    head_cos operates on the FC decision subnet (label-flip manifests here strongly)
        similarities = {}       # blended cosine (primary signal for rejection)
        head_similarities = {}  # FC-head cosine (for transparency in UI)
        full_similarities = {}  # full-vector cosine (for transparency in UI)
        norm_ratios = {}
        for cid in cids:
            blended, head_cos, full_cos = self._blended_cosine(client_updates[cid], median_delta)
            similarities[cid] = blended
            head_similarities[cid] = head_cos
            full_similarities[cid] = full_cos
            norm_ratios[cid] = round(norms[cid] / median_norm, 4)

        sim_values = np.array([similarities[cid] for cid in cids])

        # 4. Robust Z-score on blended cosine values
        median_cos = float(np.median(sim_values))
        abs_deviations = np.abs(sim_values - median_cos)
        mad_cos = float(np.median(abs_deviations))
        robust_z_denom = 1.4826 * mad_cos + 1e-8

        robust_z = {}
        for cid in cids:
            cos_i = similarities[cid]
            z_i = (cos_i - median_cos) / robust_z_denom
            robust_z[cid] = round(float(z_i), 3)

        # If detection disabled (e.g. attacked scenario):
        # Compute and report REAL cosine_similarity and robust_z for telemetry/UI visibility,
        # but accept all updates without penalty into FedAvg.
        if not detection_enabled:
            verdicts = {}
            for cid in cids:
                trust_before = self.trust_scores[cid]
                trust_after = min(100, trust_before + 10)
                self.trust_scores[cid] = trust_after
                cos_i = similarities[cid]
                z_i = robust_z[cid]
                n_ratio = norm_ratios[cid]
                u_hash = compute_update_hash(client_updates[cid])
                hosp_str = f"H{cid+1}" if isinstance(cid, int) else str(cid)

                if cos_i < 0.0:
                    reason_text = f"Update divergent (similarity {cos_i:.2f}), but accepted: defense disabled."
                else:
                    reason_text = "Update consistent with group (defense disabled)."

                verdicts[cid] = {
                    "run_id": run_id,
                    "round": round_no,
                    "hospital_id": hosp_str,
                    "client_id": cid,
                    "status": "Accepted",
                    "reason_text": reason_text,
                    "cosine_similarity": cos_i,
                    "head_cosine": head_similarities[cid],
                    "full_cosine": full_similarities[cid],
                    "robust_z": z_i,
                    "norm_ratio": n_ratio,
                    "trust_before": trust_before,
                    "trust_after": trust_after,
                    "update_hash": u_hash,
                }
            return verdicts, list(cids)

        anomalous_candidates = []
        for cid in cids:
            cos_i = similarities[cid]

            # Rejection logic:
            # Warm-up (rounds 1-2): reject only if blended_cos < -0.10
            #   (label-flip attacker training for 3 epochs will already be well below this;
            #    random init noise in round 1 keeps honest clients well above -0.10)
            # Round 3 onward: reject if blended_cos < 0.0
            #   (honest non-IID clients always have positive head cosine;
            #    label-flipping attackers have inverted FC head → blended goes negative)
            if round_no <= self.warmup_rounds:
                would_reject = bool(cos_i < -0.10)
            else:
                would_reject = bool(cos_i < 0.0)

            if would_reject:
                anomalous_candidates.append(cid)

        # Safety cap: reject at most 3 hospitals per round (lowest blended cosine first)
        anomalous_candidates.sort(key=lambda c: similarities[c])
        round_rejected_set = set(anomalous_candidates[:3])

        verdicts = {}
        accepted_candidates = []

        for cid in cids:
            trust_before = self.trust_scores[cid]
            already_excluded = self.is_excluded[cid]
            cos_i = similarities[cid]
            z_i = robust_z[cid]
            n_ratio = norm_ratios[cid]
            u_hash = compute_update_hash(client_updates[cid])
            hosp_str = f"H{cid+1}" if isinstance(cid, int) else str(cid)

            # Check if this round's update was flagged/rejected by detector math
            is_round_rejected = (cid in round_rejected_set)

            # Update sliding-window rejection history (last persistence_m rounds)
            self.rejection_history[cid].append(is_round_rejected)
            rejections_in_window = sum(self.rejection_history[cid])

            if already_excluded:
                # Hospital remains Excluded permanently for the rest of this run (zero-tolerance persistent quarantine)
                trust_after = trust_before
                status = "Excluded"
                reason_text = f"Rejected repeatedly; trust score {trust_after} is below the limit. Updates are permanently quarantined."
            elif is_round_rejected:
                # Rejected this round: trust -30
                trust_after = max(0, trust_before - 30)
                self.trust_scores[cid] = trust_after

                # Check if now becomes Excluded (trust < 50 or >= persistence_k rejections in window)
                if trust_after < 50 or rejections_in_window >= self.persistence_k:
                    self.is_excluded[cid] = True
                    status = "Excluded"
                    reason_text = f"Rejected repeatedly; trust score {trust_after} is below the limit. Updates are no longer used."
                else:
                    status = "Rejected"
                    if cos_i < 0.0:
                        reason_text = f"Update pointed opposite to the group (similarity {cos_i:.2f})."
                    else:
                        reason_text = f"Update was far less similar to the group than other hospitals (similarity {cos_i:.2f} vs group median {median_cos:.2f})."
            else:
                # Accepted this round: trust +10 (cap 100)
                trust_after = min(100, trust_before + 10)
                self.trust_scores[cid] = trust_after
                status = "Accepted"
                reason_text = "Update consistent with the group."
                accepted_candidates.append(cid)

            verdicts[cid] = {
                "run_id": run_id,
                "round": round_no,
                "hospital_id": hosp_str,
                "client_id": cid,
                "status": status,
                "reason_text": reason_text,
                "cosine_similarity": cos_i,           # blended (primary signal)
                "head_cosine": head_similarities[cid], # FC head only (most diagnostic)
                "full_cosine": full_similarities[cid], # full vector
                "robust_z": z_i,
                "norm_ratio": n_ratio,
                "trust_before": trust_before,
                "trust_after": trust_after,
                "update_hash": u_hash,
            }

        # Quorum rule: fewer than 3 accepted updates means skip aggregation
        if len(accepted_candidates) >= 3:
            trusted_ids = accepted_candidates
        else:
            # Skip aggregation, keep previous global model, record round as skipped
            trusted_ids = []

        self.verdicts_history.append(verdicts)
        return verdicts, trusted_ids

