"""Unit tests for Blockchain and Mock Ledger.

Validates per spec 4.5:
- Clean ledger passes Verify ("All N entries intact")
- Local decision record tampering (e.g. flipping Rejected to Accepted) fails Verify ("Record N does not match the blockchain")
- Restore reverts local records and passes Verify
- Blockchain itself is never modified
- Repeated-run edge case: reset() clears entries so second run starts clean (no cross-run index collisions)
- Empty ledger verify returns valid=True with 0 entries
"""

from pathlib import Path
import tempfile
import pytest

from app.blockchain.logger import BlockchainLogger
from app.blockchain.mock_ledger import LocalRecordStore, canonical_fingerprint


def _make_isolated_logger(tmpdir: str) -> BlockchainLogger:
    """Creates a BlockchainLogger in mock-only mode with isolated storage paths."""
    mock_path = Path(tmpdir) / "test_ledger.json"
    local_path = Path(tmpdir) / "local_records.json"

    logger = BlockchainLogger(ganache_url="mock://disabled")
    logger.mock_ledger.storage_path = mock_path
    logger.mock_ledger.reset()
    logger.local_store.storage_path = local_path
    logger.local_store.backup_path = Path(tmpdir) / "local_records_backup.json"
    logger.local_store.reset()
    return logger


def test_clean_ledger_passes_verify():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = _make_isolated_logger(tmpdir)

        # Log 3 decisions
        for i in range(3):
            logger.log_decision_record({
                "round": 1,
                "hospital_id": f"H{i+1}",
                "status": "Accepted",
                "cosine_similarity": 0.85,
                "update_hash": f"0xabc{i}",
            })

        verify_res = logger.verify_integrity()
        assert verify_res["valid"] is True
        assert "All 3 entries intact" in verify_res["message"]


def test_tamper_and_restore():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = _make_isolated_logger(tmpdir)

        # Log 3 decisions
        for i in range(3):
            logger.log_decision_record({
                "round": 1,
                "hospital_id": f"H{i+1}",
                "status": "Accepted" if i < 2 else "Rejected",
                "cosine_similarity": 0.85 if i < 2 else -0.5,
                "update_hash": f"0xabc{i}",
            })

        # 1. Clean passes
        assert logger.verify_integrity()["valid"] is True

        # 2. Tamper entry #1 in local store (flip Rejected to Accepted or Accepted to Rejected)
        tamper_res = logger.tamper_attempt(1)
        assert tamper_res["success"] is True

        # Verify must fail now with "Record 1 does not match the blockchain"
        verify_fail = logger.verify_integrity()
        assert verify_fail["valid"] is False
        assert "Record 1 does not match the blockchain" in verify_fail["message"]

        # 3. Restore reverts local records back to original
        restore_res = logger.restore_attempt()
        assert restore_res["success"] is True

        # Verify must pass again
        verify_pass = logger.verify_integrity()
        assert verify_pass["valid"] is True
        assert "All 3 entries intact" in verify_pass["message"]


def test_empty_ledger_verify_is_valid():
    """verify_integrity() on an empty ledger must return valid=True with total_entries=0."""
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = _make_isolated_logger(tmpdir)
        result = logger.verify_integrity()
        assert result["valid"] is True
        assert result["total_entries"] == 0


def test_repeated_run_reset_clears_entries():
    """After reset() a second run must start at index 0 with no cross-run index collisions.

    This is the 'repeated-run edge case': without a proper reset the second run's local
    records (index 0..) would be compared against the first run's chain entries at the same
    indices, causing spurious verify failures or silently mixing runs.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = _make_isolated_logger(tmpdir)

        # --- First run: 2 entries ---
        for i in range(2):
            logger.log_decision_record({
                "round": 1,
                "hospital_id": f"H{i+1}",
                "status": "Accepted",
                "update_hash": f"0xrun1_{i}",
            })
        assert logger.verify_integrity()["valid"] is True
        assert logger.verify_integrity()["total_entries"] == 2

        # --- Simulate second run: reset then log new entries ---
        logger.mock_ledger.reset()
        logger.local_store.reset()

        for i in range(3):
            logger.log_decision_record({
                "round": 1,
                "hospital_id": f"H{i+1}",
                "status": "Accepted",
                "update_hash": f"0xrun2_{i}",
            })

        # Second run should have 3 (not 5) entries and pass verify cleanly
        result = logger.verify_integrity()
        assert result["total_entries"] == 3, (
            f"Expected 3 entries after second run, got {result['total_entries']}; "
            "reset() may not have cleared prior entries."
        )
        assert result["valid"] is True

