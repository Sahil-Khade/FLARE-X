"""Shared, fully deterministic FL experiment execution module.

Enforces:
- Strict multi-framework seeding (Python random, NumPy, PyTorch CPU/CUDA).
- Deterministic PyTorch execution (torch.use_deterministic_algorithms(True)).
- Standardized execution lifecycle identical across simulation, CLI, and multi-seed benchmarks.
- Support for Byzantine baselines: Coordinate-wise Median, Trimmed Mean, Krum.
- Full telemetry: weights SHA-256 (init and final), confusion matrix, per-round admission logs,
  and diagnostic metrics (L2 norm, head/full/blended cosine to median, cosine to honest mean).
"""

import collections
import hashlib
import random
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from app import config
from app.data.loader import get_val_loader, get_test_loader
from app.data.partition import partition_data
from app.detection.detector import PoisonDetector
from app.fl.client import HospitalClient
from app.fl.server import FLServer
from app.fl.utils import flatten_weights, unflatten_weights, get_model_weights


def set_determinism(seed: int):
    """Sets full determinism across Python random, NumPy, and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def compute_weights_hash(weights: List[np.ndarray]) -> str:
    """Computes deterministic SHA-256 hex digest of parameter arrays."""
    data = b"".join([w.astype(np.float32).tobytes() for w in weights])
    return hashlib.sha256(data).hexdigest()


def aggregate_coordinate_median(
    client_updates: Dict[int, np.ndarray],
    current_weights: List[np.ndarray],
) -> List[np.ndarray]:
    """Coordinate-wise Median Aggregation (Yin et al., ICML 2018).
    Formula: (Delta_w_med)_j = median({Delta_w_{i,j}}_{i=1}^n).
    """
    matrix = np.stack([client_updates[cid] for cid in sorted(client_updates.keys())], axis=0)
    median_delta = np.median(matrix, axis=0)
    flat_current = flatten_weights(current_weights)
    new_flat = flat_current + median_delta
    return unflatten_weights(new_flat, current_weights)


def aggregate_trimmed_mean(
    client_updates: Dict[int, np.ndarray],
    current_weights: List[np.ndarray],
    trim_count: int = 2,
) -> List[np.ndarray]:
    """Trimmed-mean Aggregation (Yin et al., ICML 2018).
    Formula: (Delta_w_trim)_j = 1/(n - 2k) * sum_{i=k+1}^{n-k} Delta_w_{(i),j}
    Trims the smallest trim_count and largest trim_count values for each coordinate.
    """
    matrix = np.stack([client_updates[cid] for cid in sorted(client_updates.keys())], axis=0)
    n_clients = matrix.shape[0]
    sorted_matrix = np.sort(matrix, axis=0)
    # Trim k each side: slice [trim_count : n_clients - trim_count]
    trimmed_slice = sorted_matrix[trim_count : n_clients - trim_count, :]
    trimmed_mean_delta = np.mean(trimmed_slice, axis=0)
    flat_current = flatten_weights(current_weights)
    new_flat = flat_current + trimmed_mean_delta
    return unflatten_weights(new_flat, current_weights)


def aggregate_krum(
    client_updates: Dict[int, np.ndarray],
    current_weights: List[np.ndarray],
    f: int = 2,
) -> List[np.ndarray]:
    """Krum Aggregation (Blanchard et al., NeurIPS 2017).
    Formula: i* = argmin_i sum_{j in N_i} ||Delta_w_i - Delta_w_j||^2, where |N_i| = n - f - 2.
    Returns the update vector Delta_w_{i*} with minimal distance sum.
    """
    cids = sorted(client_updates.keys())
    n = len(cids)
    matrix = np.stack([client_updates[cid] for cid in cids], axis=0)
    k = max(1, n - f - 2)

    # Pairwise squared Euclidean distances
    diffs = matrix[:, np.newaxis, :] - matrix[np.newaxis, :, :]
    dists = np.sum(diffs ** 2, axis=-1)

    scores = []
    for i in range(n):
        # Sort distances to other clients (excluding self at index 0)
        row_dists = np.sort(dists[i])
        score_i = float(np.sum(row_dists[1 : k + 1]))
        scores.append(score_i)

    best_idx = int(np.argmin(scores))
    selected_delta = matrix[best_idx]
    flat_current = flatten_weights(current_weights)
    new_flat = flat_current + selected_delta
    return unflatten_weights(new_flat, current_weights)


def run_fl_experiment(
    seed: int = 42,
    scenario: str = "defended",
    rounds: int = 10,
    num_clients: int = 8,
    malicious_ids: Optional[List[int]] = None,
    attack_type: str = "label_flip",
    batch_size: int = 32,
    local_epochs: int = 1,
    lr: float = 0.001,
    partition_seed: int = 445,
    resolution: int = 28,
    stateless_gate: bool = False,
    aggregation_method: str = "fedavg",
    krum_f: int = 2,
    head_param_count: Optional[int] = None,
    record_diagnostics: bool = False,
    trim_count: int = 2,
) -> Dict[str, Any]:
    """Single shared FL experiment execution path.

    Args:
        seed: Random seed for PyTorch, NumPy, and random.
        scenario: 'clean', 'attacked', or 'defended'.
        rounds: Number of communication rounds.
        num_clients: Total hospital clients.
        malicious_ids: Client IDs executing poisoning attack.
        attack_type: 'label_flip' or 'sign_flip'.
        batch_size: Training batch size.
        local_epochs: Local training epochs per hospital.
        lr: Local optimizer learning rate.
        partition_seed: Seed for Dirichlet partitioning.
        resolution: Image resolution (28, 64, or 128).
        stateless_gate: If True, disables persistent exclusion (P1 ablation).
        aggregation_method: 'fedavg', 'median', 'trimmed_mean', or 'krum'.
        record_diagnostics: If True, records per-client L2 norms and cosines to median/honest mean.

    Returns:
        Dict containing full test metrics, confusion matrix, weights hashes, and round logs.
    """
    if malicious_ids is None:
        malicious_ids = [3, 7] if scenario != "clean" else []

    detection_enabled = (scenario == "defended")

    # Set full multi-framework determinism
    set_determinism(seed)

    server = FLServer(resolution=resolution)
    init_weights_hash = compute_weights_hash(server.get_global_weights())

    detector = PoisonDetector(
        mad_threshold=config.MAD_THRESHOLD,
        persistence_k=config.PERSISTENCE_K,
        persistence_m=config.PERSISTENCE_M,
        warmup_rounds=config.WARMUP_ROUNDS,
        head_param_count=head_param_count,
        stateless_gate=stateless_gate,
    )

    val_loader = get_val_loader(batch_size=batch_size, size=resolution)
    test_loader = get_test_loader(batch_size=batch_size, size=resolution)

    client_loaders, partition_stats = partition_data(
        num_clients=num_clients,
        batch_size=batch_size,
        seed=partition_seed,
        size=resolution,
    )
    clients = {cid: HospitalClient(cid, client_loaders[cid], resolution=resolution) for cid in range(num_clients)}

    per_round_logs = []
    diagnostics_log = []

    for r in range(1, rounds + 1):
        global_w = server.get_global_weights()
        client_updates = {}
        sample_counts = {}

        for cid in sorted(clients.keys()):
            client = clients[cid]
            is_mal = (cid in malicious_ids)
            delta, count, _ = client.train(
                global_weights=global_w,
                epochs=local_epochs,
                lr=lr,
                is_malicious=is_mal,
                attack_type=attack_type,
            )
            client_updates[cid] = delta
            sample_counts[cid] = count

        verdicts, trusted_ids = detector.evaluate_round(
            round_no=r,
            client_updates=client_updates,
            detection_enabled=detection_enabled,
            run_id=scenario,
        )

        # Collect diagnostics if requested
        if record_diagnostics:
            # Median delta across all clients
            all_deltas = np.stack([client_updates[cid] for cid in sorted(clients.keys())], axis=0)
            median_delta = np.median(all_deltas, axis=0)
            
            # Honest deltas only
            honest_cids = [cid for cid in sorted(clients.keys()) if cid not in malicious_ids]
            if honest_cids:
                honest_deltas = np.stack([client_updates[cid] for cid in honest_cids], axis=0)
                mean_honest_delta = np.mean(honest_deltas, axis=0)
            else:
                mean_honest_delta = median_delta

            round_diag = {"round": r, "clients": {}}
            for cid in sorted(clients.keys()):
                d = client_updates[cid]
                l2_norm = float(np.linalg.norm(d))
                blended, head_c, full_c = detector._blended_cosine(d, median_delta)
                cos_to_honest = float(detector._cosine_sim(d, mean_honest_delta))
                round_diag["clients"][cid] = {
                    "is_attacker": (cid in malicious_ids),
                    "l2_norm": round(l2_norm, 4),
                    "blended_cos_to_median": round(blended, 4),
                    "head_cos_to_median": round(head_c, 4),
                    "full_cos_to_median": round(full_c, 4),
                    "cos_to_honest_mean": round(cos_to_honest, 4),
                }
            diagnostics_log.append(round_diag)

        # Aggregation step
        if aggregation_method == "fedavg":
            if detection_enabled:
                if trusted_ids:
                    trusted_tuples = [(client_updates[cid], sample_counts[cid]) for cid in trusted_ids]
                    server.aggregate(trusted_tuples)
            else:
                all_tuples = [(client_updates[cid], sample_counts[cid]) for cid in sorted(clients.keys())]
                server.aggregate(all_tuples)
        elif aggregation_method == "median":
            # Baseline: Coordinate-wise median over all updates
            new_w = aggregate_coordinate_median(client_updates, server.get_global_weights())
            server.set_global_weights(new_w)
        elif aggregation_method == "trimmed_mean":
            # Baseline: Trimmed mean (configurable trim_count)
            new_w = aggregate_trimmed_mean(client_updates, server.get_global_weights(), trim_count=trim_count)
            server.set_global_weights(new_w)
        elif aggregation_method == "krum":
            # Baseline: Krum (f=krum_f)
            new_w = aggregate_krum(client_updates, server.get_global_weights(), f=krum_f)
            server.set_global_weights(new_w)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}")

        # Inter-round validation evaluation (preserves identical RNG step progression with orchestrator)
        val_metrics = server.evaluate(val_loader)

        per_round_logs.append({
            "round": r,
            "trusted_count": len(trusted_ids) if detection_enabled else len(clients),
            "admitted_clients": trusted_ids if detection_enabled else list(range(num_clients)),
            "excluded_clients": [cid for cid in sorted(clients.keys()) if cid not in trusted_ids] if detection_enabled else [],
            "val_accuracy": round(float(val_metrics["accuracy"]) * 100, 2),
            "val_loss": round(float(val_metrics["loss"]), 4),
        })

    final_test_metrics = server.evaluate(test_loader)
    final_weights = server.get_global_weights()
    final_weights_hash = compute_weights_hash(final_weights)

    honest_cids = set(cid for cid in range(num_clients) if cid not in malicious_ids)
    wrongly_excluded = sorted(list(set(
        cid for log in per_round_logs for cid in log.get("excluded_clients", []) if cid in honest_cids
    )))

    return {
        "seed": seed,
        "scenario": scenario,
        "rounds": rounds,
        "aggregation_method": aggregation_method,
        "krum_f": krum_f if aggregation_method == "krum" else None,
        "stateless_gate": stateless_gate,
        "init_weights_hash": init_weights_hash,
        "final_weights_hash": final_weights_hash,
        "accuracy": round(float(final_test_metrics["accuracy"]) * 100, 2),
        "sensitivity": round(float(final_test_metrics["recall"]) * 100, 2),
        "specificity": round(float(final_test_metrics["specificity"]) * 100, 2),
        "precision": round(float(final_test_metrics["precision"]) * 100, 2),
        "f1": round(float(final_test_metrics["f1"]), 4),
        "auc": round(float(final_test_metrics["auc"]), 4),
        "loss": round(float(final_test_metrics["loss"]), 4),
        "confusion_matrix": final_test_metrics["confusion_matrix"],
        "honest_clients_wrongly_excluded": wrongly_excluded,
        "honest_clients_wrongly_excluded_count": len(wrongly_excluded),
        "per_round_logs": per_round_logs,
        "diagnostics": diagnostics_log if record_diagnostics else None,
        "partition_stats": partition_stats,
    }

