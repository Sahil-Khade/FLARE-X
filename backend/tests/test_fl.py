"""Unit tests for Federated Learning components:
- PneumoniaCNN architecture & penultimate feature extraction
- FedAvg aggregation
- Label-flip & sign-flip attack functions
"""

import numpy as np
import torch
import pytest

from app.fl.model import PneumoniaCNN
from app.fl.attack import apply_label_flip, apply_sign_flip
from app.fl.server import FLServer
from app.fl.utils import get_model_weights, flatten_weights

def test_model_forward_and_feature_extraction():
    model = PneumoniaCNN(num_classes=2)
    x = torch.randn(4, 1, 28, 28)

    # Test forward output shape
    out = model(x)
    assert out.shape == (4, 2)

    # Test penultimate feature extraction shape (64 dimensions)
    feats = model.extract_features(x)
    assert feats.shape == (4, 64)

    # Verify last conv layer exists
    last_conv = model.get_last_conv_layer()
    assert isinstance(last_conv, torch.nn.Conv2d)
    assert last_conv.out_channels == 32

def test_label_flip_attack():
    labels = torch.tensor([0, 1, 0, 1, 1, 0])
    flipped = apply_label_flip(labels, num_classes=2)
    expected = torch.tensor([1, 0, 1, 0, 0, 1])
    assert torch.equal(flipped, expected)

def test_sign_flip_attack():
    delta = np.array([0.1, -0.2, 0.5])
    poisoned = apply_sign_flip(delta, scale=3.0)
    expected = np.array([-0.3, 0.6, -1.5])
    assert np.allclose(poisoned, expected)

def test_fedavg_aggregation():
    server = FLServer()
    initial_weights = server.get_global_weights()
    flat_init = flatten_weights(initial_weights)

    # Two updates of same size, 100 samples each
    delta1 = np.ones_like(flat_init) * 0.1
    delta2 = np.ones_like(flat_init) * 0.3

    trusted = [
        (delta1, 100),
        (delta2, 100),
    ]

    new_weights = server.aggregate(trusted)
    flat_new = flatten_weights(new_weights)

    # Weighted avg delta should be (0.1 + 0.3) / 2 = 0.2
    assert np.allclose(flat_new - flat_init, 0.2, atol=1e-5)


def test_model_resolution_architecture_alignment():
    """Validates explicit resolution guards and conv2/conv3 alignment across 28/64/128."""
    m28 = PneumoniaCNN(resolution=28)
    m64 = PneumoniaCNN(resolution=64)
    m128 = PneumoniaCNN(resolution=128)

    assert sum(p.numel() for p in m28.parameters()) == 105346
    assert sum(p.numel() for p in m64.parameters()) == 105346
    assert sum(p.numel() for p in m128.parameters()) == 494274
    assert m28.get_last_conv_layer() is m28.conv2
    assert m128.get_last_conv_layer() is m128.conv3

    with pytest.raises(ValueError, match="Unsupported PneumoniaCNN resolution"):
        PneumoniaCNN(resolution=224)


def test_runner_determinism_and_table_iv_reproduction():
    """Validates that run_fl_experiment(seed=42, scenario='defended') reproduces Table IV
    within cross-platform tolerance and produces bit-identical results across consecutive runs
    on the same machine.
    """
    from app.fl.runner import run_fl_experiment

    run1 = run_fl_experiment(seed=42, scenario="defended", rounds=10)
    run2 = run_fl_experiment(seed=42, scenario="defended", rounds=10)

    # Same-machine consecutive runs must remain strictly identical
    assert run1["accuracy"] == run2["accuracy"]
    assert run1["final_weights_hash"] == run2["final_weights_hash"]
    assert run1["confusion_matrix"] == run2["confusion_matrix"]

    # Cross-platform tolerance (±0.5 pp): Table IV baseline is 86.54% on the reference setup,
    # while another OS/PyTorch/thread-count environment (e.g., Linux PyTorch 2.15 CPU) yields 86.86%.
    assert abs(run1["accuracy"] - 86.54) <= 0.5, (
        f"Expected accuracy within 0.5 pp of 86.54%, got {run1['accuracy']}%"
    )


