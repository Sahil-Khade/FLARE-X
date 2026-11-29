"""
Ledger Write Latency Benchmark (Deliverable 6)
===============================================
30 rounds x 8 fingerprint writes per mode (local mock + Ganache).
Results saved to experiments/ganache_run/latency.json.

Usage: python scripts/measure_ledger_latency.py
Prerequisite: Ganache must be running on http://127.0.0.1:8545
"""

import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from statistics import mean, median, stdev

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

OUT_DIR = REPO_ROOT / "experiments" / "ganache_run"
OUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("latency_benchmark")

ROUNDS = 30
CLIENTS = 8
GANACHE_URL = "http://127.0.0.1:8545"
CONTRACT_ARTIFACT = REPO_ROOT / "backend" / "app" / "blockchain" / "contract_artifact.json"


def make_fingerprint(i: int) -> str:
    """Generate a deterministic 32-byte SHA-256 hex string."""
    return hashlib.sha256(f"latency_test_record_{i}".encode()).hexdigest()


def percentile(data: list, pct: float) -> float:
    """Simple percentile calculation."""
    s = sorted(data)
    idx = pct / 100.0 * (len(s) - 1)
    lo = int(idx)
    hi = lo + 1
    if hi >= len(s):
        return s[-1]
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def stats(times_ms: list) -> dict:
    return {
        "n": len(times_ms),
        "mean_ms": round(mean(times_ms), 3),
        "median_ms": round(median(times_ms), 3),
        "p95_ms": round(percentile(times_ms, 95), 3),
        "p99_ms": round(percentile(times_ms, 99), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "stdev_ms": round(stdev(times_ms) if len(times_ms) > 1 else 0.0, 3),
        "all_ms": [round(t, 3) for t in times_ms],
    }


# ------------------------------------------------------------------ #
#  Mock / local ledger benchmark                                       #
# ------------------------------------------------------------------ #
def benchmark_mock() -> list:
    """Benchmark the local hash-chain mock ledger."""
    import app.config as config
    from app.blockchain.mock_ledger import MockLedger

    # Use a temp path so we don't corrupt the real ledger
    tmp_path = OUT_DIR / "_latency_mock_tmp.json"
    ml = MockLedger(storage_path=tmp_path)
    ml.reset()

    times = []
    total_writes = ROUNDS * CLIENTS
    log.info(f"Mock benchmark: {ROUNDS} rounds × {CLIENTS} writes = {total_writes} total")

    for r in range(ROUNDS):
        for c in range(CLIENTS):
            fp = make_fingerprint(r * CLIENTS + c)
            t0 = time.perf_counter()
            ml.add_entry(
                record_hash=fp,
                round_no=r + 1,
                hospital_id=f"H{c + 1}",
                status_code=1,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            times.append(elapsed_ms)

    ml.reset()
    if tmp_path.exists():
        tmp_path.unlink()

    log.info(f"Mock: mean={mean(times):.3f}ms  p95={percentile(times,95):.3f}ms")
    return times


# ------------------------------------------------------------------ #
#  Ganache on-chain benchmark                                          #
# ------------------------------------------------------------------ #
def benchmark_ganache() -> list:
    """Benchmark on-chain Ganache fingerprint writes."""
    from web3 import Web3

    w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
    if not w3.is_connected():
        log.error(f"Ganache not reachable at {GANACHE_URL}. Skipping Ganache benchmark.")
        return []

    accounts = w3.eth.accounts
    if not accounts:
        log.error("No accounts found in Ganache.")
        return []
    account = accounts[0]
    log.info(f"Ganache connected. Account: {account}")

    # Load artifact and deploy a fresh contract for benchmarking
    if not CONTRACT_ARTIFACT.exists():
        log.error(f"Contract artifact not found: {CONTRACT_ARTIFACT}")
        return []

    artifact = json.loads(CONTRACT_ARTIFACT.read_text())
    AuditContract = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"])

    log.info("Deploying fresh AuditLog contract for latency benchmark...")
    tx_hash = AuditContract.constructor().transact({"from": account})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    contract_addr = receipt.contractAddress
    contract = w3.eth.contract(address=contract_addr, abi=artifact["abi"])
    log.info(f"Contract deployed at: {contract_addr}")

    times = []
    total_writes = ROUNDS * CLIENTS
    log.info(f"Ganache benchmark: {ROUNDS} rounds × {CLIENTS} writes = {total_writes} total")

    for r in range(ROUNDS):
        for c in range(CLIENTS):
            fp_hex = make_fingerprint(r * CLIENTS + c)
            fp_bytes = bytes.fromhex(fp_hex)
            t0 = time.perf_counter()
            tx = contract.functions.logEntry(
                fp_bytes,
                r + 1,
                f"H{c + 1}",
                1,
            ).transact({"from": account})
            w3.eth.wait_for_transaction_receipt(tx)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            times.append(elapsed_ms)

        log.info(f"  Round {r+1}/{ROUNDS} done  (last write: {times[-1]:.1f}ms)")

    log.info(f"Ganache: mean={mean(times):.1f}ms  p95={percentile(times,95):.1f}ms")
    return times


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #
def main():
    log.info("=" * 60)
    log.info("Ledger Write Latency Benchmark")
    log.info(f"  Rounds  : {ROUNDS}")
    log.info(f"  Clients : {CLIENTS}")
    log.info(f"  Total   : {ROUNDS * CLIENTS} writes per mode")
    log.info("=" * 60)

    mock_times = benchmark_mock()
    ganache_times = benchmark_ganache()

    result = {
        "config": {
            "rounds": ROUNDS,
            "clients_per_round": CLIENTS,
            "total_writes_per_mode": ROUNDS * CLIENTS,
        },
        "mock": stats(mock_times) if mock_times else {"error": "No data"},
        "ganache": stats(ganache_times) if ganache_times else {"error": "Ganache not reachable"},
    }

    out_path = OUT_DIR / "latency.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info(f"\nResults saved to {out_path}")

    log.info("\n" + "=" * 60)
    log.info("LATENCY SUMMARY")
    log.info("=" * 60)
    if mock_times:
        log.info(f"  Mock   : mean={result['mock']['mean_ms']:.3f}ms  "
                 f"p95={result['mock']['p95_ms']:.3f}ms  "
                 f"max={result['mock']['max_ms']:.3f}ms")
    if ganache_times:
        log.info(f"  Ganache: mean={result['ganache']['mean_ms']:.1f}ms  "
                 f"p95={result['ganache']['p95_ms']:.1f}ms  "
                 f"max={result['ganache']['max_ms']:.1f}ms")
    log.info("=" * 60)
    return result


if __name__ == "__main__":
    main()
