"""Central configuration for Federated Learning with Poisoning Attack Detection

Single source of truth. All hyperparameters, paths, and operational defaults
are defined here. No magic numbers elsewhere.
"""

import os
from pathlib import Path
from pydantic import BaseModel, Field, model_validator
from typing import List, Literal, Optional

# Root Directories
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
BASE_DIR = BACKEND_DIR.parent

DATA_DIR = BASE_DIR / "data" / "medmnist"
RESULTS_DIR = BASE_DIR / "experiments" / "results"
CHECKPOINTS_DIR = BASE_DIR / "experiments" / "results" / "defended"
SAMPLE_IMAGES_DIR = BASE_DIR / "sample_images"
BLOCKCHAIN_DIR = APP_DIR / "blockchain"
CONTRACT_PATH = BLOCKCHAIN_DIR / "contracts" / "AuditLog.sol"
MOCK_LEDGER_PATH = BLOCKCHAIN_DIR / "mock_ledger.json"
LOCAL_RECORDS_PATH = BLOCKCHAIN_DIR / "local_records.json"
LOCAL_RECORDS_BACKUP_PATH = BLOCKCHAIN_DIR / "local_records_backup.json"

MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
SAMPLES_MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

VALID_RESOLUTIONS = (28, 64, 128)


def get_selected_final_model():
    """Selects whichever production checkpoint has the highest validation accuracy.
    Validates that meta JSON specifies a supported resolution (28, 64, or 128).
    If only one valid checkpoint exists, use it. If none exist, returns (None, None).
    """
    import json
    candidates = []
    if MODELS_DIR.exists():
        for meta_file in MODELS_DIR.glob("final_model_*_meta.json"):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                res = meta.get("resolution")
                if res not in VALID_RESOLUTIONS:
                    continue
                pth_file = MODELS_DIR / f"final_model_{res}.pth"
                if not pth_file.exists():
                    stem = meta_file.name.replace("_meta.json", ".pth")
                    pth_file = MODELS_DIR / stem
                if pth_file.exists():
                    val_acc = float(meta.get("validation_accuracy", meta.get("val_accuracy", 0.0)))
                    candidates.append((val_acc, pth_file, meta))
            except Exception:
                continue

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][2]

class _FinalModelPathProxy:
    @property
    def _path(self) -> Path:
        best_path, _ = get_selected_final_model()
        if best_path is not None:
            return best_path
        return MODELS_DIR / "final_model_64.pth"

    def __getattr__(self, name):
        return getattr(self._path, name)

    def __str__(self):
        return str(self._path)

    def __fspath__(self):
        return str(self._path)

    def exists(self) -> bool:
        best_path, _ = get_selected_final_model()
        return best_path is not None and best_path.exists()

FINAL_MODEL_PATH = _FinalModelPathProxy()

# Ensure all essential directories exist
for p in [DATA_DIR, RESULTS_DIR, CHECKPOINTS_DIR, SAMPLE_IMAGES_DIR, BLOCKCHAIN_DIR, MODELS_DIR, SAMPLES_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Default FL & Training Hyperparameters (Single Source of Truth)
# ---------------------------------------------------------------------------
NUM_CLIENTS: int = 8
NUM_ROUNDS: int = 10
LOCAL_EPOCHS: int = 1
BATCH_SIZE: int = 32
LEARNING_RATE: float = 0.001
SEED: int = 42
STEP_DELAY_SECONDS: float = 1.2  # 1.2s pause between the 6 simulation phases (~8s per round)

# Simulation / benchmark FL resolution (28x28) vs production CLI models (64x64 / 128x128 in MODELS_DIR).
DATASET: str = "pneumoniamnist"
NUM_CLASSES: int = 2
IMAGE_SIZE: int = 28
INPUT_SHAPE: tuple = (1, 28, 28)
DIRICHLET_ALPHA: float = 2.0
MIN_CLIENT_SAMPLES: int = 200
PARTITION_SEED: int = 445
MIN_CLASS_RATIO: float = 0.18  # Minimum class ratio floor (~18% vs dataset 25.8% minority class)

# ---------------------------------------------------------------------------
# Attack & Detection Settings
# ---------------------------------------------------------------------------
ATTACK_TYPE: Literal["label_flip", "sign_flip"] = "label_flip"
DEFAULT_MALICIOUS_CLIENTS: List[int] = [3, 7]  # 2 of 8 clients compromised in attack simulation setup
SIGN_FLIP_SCALE: float = 5.0

# Detection thresholds & persistence parameters
# Active rejection gate uses blended cosine thresholds in PoisonDetector:
#   - Warmup (rounds <= WARMUP_ROUNDS): blended_cos < -0.10
#   - Operational (rounds > WARMUP_ROUNDS): blended_cos < 0.00
# MAD_THRESHOLD is an advisory telemetry reference only; robust_z does not decide rejection.
MAD_THRESHOLD: float = 4.50         # Advisory MAD robust-Z telemetry reference (non-gating)
# Note: With initial trust=100 and rejection penalty=-30, 2 consecutive rejections yield trust=40 (< 50),
# satisfying both the trust floor and K=2 of M=3 persistence rules (strict 2-strike permanent exclusion).
PERSISTENCE_K: int = 2              # Exclude after K rejections in last M rounds (or trust < 50)
PERSISTENCE_M: int = 3              # Sliding window size M
WARMUP_ROUNDS: int = 2              # Warmup rounds using relaxed -0.10 cosine threshold

# ---------------------------------------------------------------------------
# Inference & OOD Settings
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD: float = 0.70        # Soft uncertainty threshold for prediction warnings
OOD_COLOR_DIFF_THRESHOLD: float = 20.0    # Max mean channel diff (0..255 scale) for grayscale radiographs
MAX_COLOR_DIFF: float = 0.15              # Legacy normalized equivalent kept for config compatibility
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB upload cap for /api/predict
XAI_ENABLED: bool = True                  # Enable PyTorch Grad-CAM explainability overlay

# ---------------------------------------------------------------------------
# Blockchain Settings
# ---------------------------------------------------------------------------
BLOCKCHAIN_MODE: Literal["ganache", "mock", "disabled"] = os.getenv("BLOCKCHAIN_MODE", "ganache")  # type: ignore[assignment]
GANACHE_URL: str = os.getenv("GANACHE_URL", "http://127.0.0.1:8545")
DEPLOY_ACCOUNT_INDEX: int = 0
CONTRACT_ADDRESS_FILE = BLOCKCHAIN_DIR / "contract_address.json"

# ---------------------------------------------------------------------------
# Pre-set Scenarios
# ---------------------------------------------------------------------------
SCENARIO_CLEAN = "clean"
SCENARIO_ATTACKED = "attacked"
SCENARIO_DEFENDED = "defended"
ALLOWED_SCENARIOS = (SCENARIO_CLEAN, SCENARIO_ATTACKED, SCENARIO_DEFENDED)

SCENARIOS = {
    SCENARIO_CLEAN: {
        "name": "Normal (Clean)",
        "description": "Baseline federated training with all honest hospital nodes and detection active.",
        "malicious_ids": [],
        "detection": True,
        "attack_type": "label_flip",
    },
    SCENARIO_ATTACKED: {
        "name": "Attacked (No Detection)",
        "description": "Poisoning attack active with detection disabled. Poisoned updates degrade global accuracy.",
        "malicious_ids": DEFAULT_MALICIOUS_CLIENTS,
        "detection": False,
        "attack_type": "label_flip",
    },
    SCENARIO_DEFENDED: {
        "name": "Protected (Attack + Detection)",
        "description": "Poisoning attack active with cosine MAD anomaly detection and persistence exclusion enabled.",
        "malicious_ids": DEFAULT_MALICIOUS_CLIENTS,
        "detection": True,
        "attack_type": "label_flip",
    },
}

# ---------------------------------------------------------------------------
# Dynamic Run Configuration Model (Settable via API / UI at runtime)
# ---------------------------------------------------------------------------
class RunConfig(BaseModel):
    scenario: Literal["clean", "attacked", "defended", "custom"] = "defended"
    num_clients: int = Field(default=NUM_CLIENTS, ge=2, le=16)
    malicious_ids: List[int] = Field(default_factory=lambda: list(DEFAULT_MALICIOUS_CLIENTS))
    detection: bool = True
    attack_type: Literal["label_flip", "sign_flip"] = ATTACK_TYPE
    rounds: int = Field(default=NUM_ROUNDS, ge=1, le=100)
    local_epochs: int = Field(default=LOCAL_EPOCHS, ge=1, le=10)
    batch_size: int = Field(default=BATCH_SIZE, ge=4, le=128)
    learning_rate: float = Field(default=LEARNING_RATE, gt=0, le=0.1)
    speed_ms: int = Field(default=100, ge=0, le=2000)  # Delay between rounds for animation
    seed: int = SEED
    partition_seed: int = PARTITION_SEED

    @model_validator(mode="after")
    def validate_malicious_ids(self) -> "RunConfig":
        for cid in self.malicious_ids:
            if cid < 0 or cid >= self.num_clients:
                raise ValueError(f"malicious_ids entry {cid} out of range [0, {self.num_clients - 1}]")
        if len(set(self.malicious_ids)) != len(self.malicious_ids):
            raise ValueError("malicious_ids must not contain duplicates")
        return self


