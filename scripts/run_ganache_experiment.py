"""
Ganache Experiment Runner (Deliverables 3-5)
============================================
- Runs the defended scenario (seed 42) with Ganache blockchain mode
- Verifies: mode=="ganache", entryCount==80, integrity check passes
- Tamper record 0: verify fails at correct index
- Restore: verify passes again
- Compares decisions & cosine values with committed mock run
- Saves all outputs to experiments/ganache_run/

Usage: python scripts/run_ganache_experiment.py
Prerequisite: Ganache must be running on http://127.0.0.1:8545
"""

import asyncio
import json
import sys
import logging
from pathlib import Path
from typing import Dict, List

# Setup paths
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

OUT_DIR = REPO_ROOT / "experiments" / "ganache_run"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Patch RESULTS_DIR before importing anything that uses it
import app.config as config
_original_results_dir = config.RESULTS_DIR
config.RESULTS_DIR = OUT_DIR           # redirect saves to ganache_run/
config.CHECKPOINTS_DIR = OUT_DIR       # don't clobber defended checkpoints
config.STEP_DELAY_SECONDS = 0.0        # no animation delay (script mode)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(OUT_DIR / "experiment.log"), mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger("ganache_experiment")

# ------------------------------------------------------------------ #
#  Step 1: Confirm Ganache is reachable before importing orchestrator  #
# ------------------------------------------------------------------ #
def check_ganache() -> bool:
    try:
        from web3 import Web3
        w3 = Web3(Web3.HTTPProvider(config.GANACHE_URL))
        ok = w3.is_connected()
        if ok:
            log.info(f"Ganache reachable at {config.GANACHE_URL}")
            accs = w3.eth.accounts
            log.info(f"Accounts available: {len(accs)}  first={accs[0] if accs else 'none'}")
        else:
            log.error("Ganache is NOT reachable. Start it first:\n"
                      "  npx ganache --database.dbPath ./ganache-db --wallet.deterministic --server.port 8545")
        return ok
    except Exception as e:
        log.error(f"Web3 check failed: {e}")
        return False

# ------------------------------------------------------------------ #
#  Step 2: Clear stale contract address so logger auto-deploys fresh   #
# ------------------------------------------------------------------ #
def clear_old_contract():
    cf = config.CONTRACT_ADDRESS_FILE
    if cf.exists():
        old = json.loads(cf.read_text())
        log.info(f"Removing stale contract address file: {old.get('address','?')}")
        cf.unlink()
    # Also clear mock ledger so we start fresh
    ml = config.MOCK_LEDGER_PATH
    if ml.exists():
        ml.unlink()
        log.info("Cleared stale mock ledger.")

# ------------------------------------------------------------------ #
#  Step 3: Run the simulation                                          #
# ------------------------------------------------------------------ #
async def run_defended_scenario():
    from app.orchestrator import FLOrchestrator
    orch = FLOrchestrator()

    log.info(f"BlockchainLogger mode after init: {orch.blockchain.mode}")
    if orch.blockchain.mode != "ganache":
        log.error("BlockchainLogger did NOT connect to Ganache! Aborting.")
        sys.exit(1)

    run_cfg = config.RunConfig(
        scenario="defended",
        num_clients=8,
        malicious_ids=[3, 7],       # H4 and H8 (0-indexed 3,7)
        detection=True,
        attack_type="label_flip",
        rounds=10,
        local_epochs=1,
        batch_size=32,
        seed=42,
        partition_seed=config.PARTITION_SEED,
        speed_ms=0,
    )
    log.info("Starting defended scenario (seed=42, 10 rounds, 8 clients, H4+H8 label-flip, detection=ON)...")
    summary = await orch.run_simulation(run_cfg)
    log.info(f"Simulation complete: {json.dumps(summary, indent=2)}")
    return orch, summary

# ------------------------------------------------------------------ #
#  Step 4: Verify entryCount == 80 and integrity check                 #
# ------------------------------------------------------------------ #
def verify_blockchain(orch) -> Dict:
    bc = orch.blockchain

    # entryCount on Ganache contract
    if bc.mode == "ganache" and bc.contract is not None:
        entry_count = bc.contract.functions.entryCount().call()
    else:
        entry_count = bc.mock_ledger.entry_count()

    log.info(f"Blockchain mode: {bc.mode}")
    log.info(f"Contract entryCount: {entry_count}")
    assert entry_count == 80, f"Expected entryCount=80, got {entry_count}"
    log.info("✓ entryCount == 80")

    # Integrity verify
    verify_result = bc.verify_integrity()
    log.info(f"Verify result: valid={verify_result['valid']}, "
             f"total={verify_result['total_entries']}, "
             f"mismatches={verify_result['mismatch_count']}")
    assert verify_result["valid"], f"Integrity check failed! {verify_result}"
    log.info("✓ Integrity verify passed")

    check = {
        "mode": bc.mode,
        "entryCount": entry_count,
        "entryCount_check_passed": entry_count == 80,
    }
    return check, verify_result

# ------------------------------------------------------------------ #
#  Step 5: Tamper index 0 → verify fails; restore → verify passes     #
# ------------------------------------------------------------------ #
def tamper_restore_test(orch) -> Dict:
    bc = orch.blockchain

    # Tamper record at index 0
    tamper_result = bc.tamper_attempt(index=0)
    log.info(f"Tamper result: {tamper_result}")
    assert tamper_result.get("success"), f"Tamper failed: {tamper_result}"

    verify_fail = bc.verify_integrity()
    log.info(f"Post-tamper verify: valid={verify_fail['valid']}, mismatches={verify_fail['mismatch_count']}")
    assert not verify_fail["valid"], "Expected verify to FAIL after tamper, but it passed!"
    tampered_index = verify_fail["mismatches"][0]["index"]
    assert tampered_index == 0, f"Expected mismatch at index 0, got {tampered_index}"
    log.info(f"✓ Verify correctly failed at index {tampered_index}")

    # Restore
    restore_result = bc.restore_attempt()
    log.info(f"Restore result: {restore_result}")
    assert restore_result.get("success"), f"Restore failed: {restore_result}"

    verify_pass = bc.verify_integrity()
    log.info(f"Post-restore verify: valid={verify_pass['valid']}")
    assert verify_pass["valid"], f"Verify FAILED after restore! {verify_pass}"
    log.info("✓ Verify passed after restore")

    return {
        "tamper": tamper_result,
        "verify_after_tamper": {
            "valid": verify_fail["valid"],
            "mismatch_at_index": tampered_index,
            "total_mismatches": verify_fail["mismatch_count"],
        },
        "restore": restore_result,
        "verify_after_restore": {
            "valid": verify_pass["valid"],
            "total_entries": verify_pass["total_entries"],
        },
    }

# ------------------------------------------------------------------ #
#  Step 6: Compare with committed mock run                             #
# ------------------------------------------------------------------ #
def compare_with_mock_run(ganache_records_path: Path) -> Dict:
    mock_records_path = _original_results_dir / "defended" / "records.json"
    if not mock_records_path.exists():
        log.warning(f"Mock run records not found at {mock_records_path}")
        return {"error": "Mock records not found", "path": str(mock_records_path)}
    if not ganache_records_path.exists():
        log.warning(f"Ganache records not found at {ganache_records_path}")
        return {"error": "Ganache records not found", "path": str(ganache_records_path)}

    mock_recs = json.loads(mock_records_path.read_text())
    ganache_recs = json.loads(ganache_records_path.read_text())

    log.info(f"Mock run records: {len(mock_recs)}, Ganache run records: {len(ganache_recs)}")

    diffs = []
    min_len = min(len(mock_recs), len(ganache_recs))
    for i in range(min_len):
        m = mock_recs[i]
        g = ganache_recs[i]
        field_diffs = {}
        for field in ["status", "cosine_similarity", "hospital_id", "round", "client_id"]:
            mv = m.get(field)
            gv = g.get(field)
            if isinstance(mv, float) and isinstance(gv, float):
                if abs(mv - gv) > 1e-6:
                    field_diffs[field] = {"mock": mv, "ganache": gv}
            elif mv != gv:
                field_diffs[field] = {"mock": mv, "ganache": gv}
        if field_diffs:
            diffs.append({"index": i, "differences": field_diffs})

    if len(mock_recs) != len(ganache_recs):
        diffs.append({
            "length_mismatch": True,
            "mock_count": len(mock_recs),
            "ganache_count": len(ganache_recs),
        })

    log.info(f"Records compared: {min_len}. Differences found: {len(diffs)}")
    if diffs:
        for d in diffs[:5]:
            log.warning(f"  Diff at index {d.get('index','?')}: {d}")
    else:
        log.info("✓ No differences in status/cosine/hospital_id/round between mock and Ganache runs")

    return {
        "mock_records_count": len(mock_recs),
        "ganache_records_count": len(ganache_recs),
        "compared_count": min_len,
        "differences_count": len(diffs),
        "differences": diffs,
        "summary": "MATCH" if not diffs else "DIFFERENCES FOUND",
    }

# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #
async def main():
    log.info("=" * 60)
    log.info("AntiFLearning Ganache Experiment")
    log.info("=" * 60)

    if not check_ganache():
        sys.exit(1)

    clear_old_contract()

    # Run simulation
    orch, summary = await run_defended_scenario()

    # Read back event log to confirm mode in emitted events
    event_log_path = OUT_DIR / "defended" / "event_log.json"
    ganache_event_log_path = OUT_DIR / "event_log.json"
    if event_log_path.exists():
        events = json.loads(event_log_path.read_text())
        # Find a ledger_written event and confirm mode
        ledger_events = [e for e in events if e.get("type") == "ledger_written"]
        if ledger_events:
            last_mode = ledger_events[-1].get("data", {}).get("mode")
            log.info(f"Event log ledger_written mode: {last_mode}")
            assert last_mode == "ganache", f"Expected mode=ganache in events, got {last_mode}"
            log.info("✓ event_log confirms mode='ganache'")
        # Copy event_log to top-level for convenience
        import shutil
        shutil.copy2(event_log_path, ganache_event_log_path)
        # Also copy records.json and metrics.json to top-level
        for fname in ["records.json", "metrics.json"]:
            src = OUT_DIR / "defended" / fname
            if src.exists():
                shutil.copy2(src, OUT_DIR / fname)
                log.info(f"Copied {fname} to ganache_run/{fname}")
    else:
        log.warning(f"event_log.json not found at expected path {event_log_path}")

    # Verify entryCount and integrity
    entrycount_check, verify_result = verify_blockchain(orch)
    (OUT_DIR / "entrycount_check.json").write_text(json.dumps(entrycount_check, indent=2), encoding="utf-8")
    (OUT_DIR / "verify_result.json").write_text(json.dumps(verify_result, indent=2), encoding="utf-8")
    log.info(f"Saved entrycount_check.json and verify_result.json")

    # Tamper/restore test
    tamper_restore = tamper_restore_test(orch)
    (OUT_DIR / "tamper_restore_check.json").write_text(json.dumps(tamper_restore, indent=2), encoding="utf-8")
    log.info(f"Saved tamper_restore_check.json")

    # Compare with mock run
    ganache_records_path = OUT_DIR / "records.json"
    comparison = compare_with_mock_run(ganache_records_path)
    (OUT_DIR / "comparison_report.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    log.info(f"Saved comparison_report.json")

    # Summary
    log.info("\n" + "=" * 60)
    log.info("EXPERIMENT SUMMARY")
    log.info("=" * 60)
    log.info(f"  Blockchain mode      : {orch.blockchain.mode}")
    log.info(f"  Contract entryCount  : {entrycount_check['entryCount']}")
    log.info(f"  entryCount == 80     : {entrycount_check['entryCount_check_passed']}")
    log.info(f"  Integrity verify     : {'PASSED' if verify_result['valid'] else 'FAILED'}")
    log.info(f"  Tamper/restore test  : {'PASSED' if tamper_restore['verify_after_restore']['valid'] else 'FAILED'}")
    log.info(f"  vs Mock run          : {comparison.get('summary', 'N/A')}")
    log.info(f"  Outputs saved to     : {OUT_DIR}")
    log.info("=" * 60)

    return {
        "mode": orch.blockchain.mode,
        "entrycount_check": entrycount_check,
        "verify_result": verify_result["valid"],
        "tamper_restore_passed": tamper_restore["verify_after_restore"]["valid"],
        "comparison": comparison.get("summary"),
    }


if __name__ == "__main__":
    result = asyncio.run(main())
    print("\nFinal result:", json.dumps(result, indent=2))
