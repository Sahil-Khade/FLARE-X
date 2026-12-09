"""Shared pytest fixtures, including clean-clone checkpoint fallback."""

import pytest
import torch
from app import config
from app.fl.model import PneumoniaCNN
from app.main import reload_inference_model


@pytest.fixture
def ensure_inference_checkpoint(tmp_path):
    """Uses the real local checkpoint when present; otherwise creates a temporary
    non-constant 28x28 PneumoniaCNN checkpoint so prediction-dependent tests
    exercise the full pipeline on fresh GitHub clones without skipping or weakening assertions.
    """
    real_path, _ = config.get_selected_final_model()
    if real_path is not None and real_path.exists():
        yield
        return

    torch.manual_seed(42)
    model = PneumoniaCNN(num_classes=2, resolution=28)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    x_synth = torch.cat([
        torch.full((1, 1, 28, 28), -0.8),
        torch.full((1, 1, 28, 28), 0.8),
    ], dim=0)
    y_synth = torch.tensor([0, 1], dtype=torch.long)
    for _ in range(3):
        opt.zero_grad()
        loss_fn(model(x_synth), y_synth).backward()
        opt.step()

    ckpt_path = tmp_path / "clean_clone_28.pth"
    torch.save(model.state_dict(), ckpt_path)
    meta = {
        "resolution": 28,
        "validation_accuracy": 0.5,
        "test_accuracy": 0.5,
        "sensitivity": 0.5,
        "specificity": 0.5,
    }

    orig_fn = config.get_selected_final_model
    config.get_selected_final_model = lambda: (ckpt_path, meta)
    try:
        reload_inference_model()
        yield
    finally:
        config.get_selected_final_model = orig_fn
        try:
            reload_inference_model()
        except Exception:
            pass
