import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from backend.app.fl.runner import run_fl_experiment

print("--- Run 1: Stateless Seed 42 ---")
res1 = run_fl_experiment(seed=42, scenario="defended", stateless_gate=True, rounds=10)
print(f"Run 1 -> Acc: {res1['accuracy']}%, Sens: {res1['sensitivity']}%, Spec: {res1['specificity']}%, Hash: {res1['final_weights_hash']}")

print("\n--- Run 2: Stateless Seed 42 ---")
res2 = run_fl_experiment(seed=42, scenario="defended", stateless_gate=True, rounds=10)
print(f"Run 2 -> Acc: {res2['accuracy']}%, Sens: {res2['sensitivity']}%, Spec: {res2['specificity']}%, Hash: {res2['final_weights_hash']}")

print(f"\nBit-identical: {res1['final_weights_hash'] == res2['final_weights_hash']}")
print(f"Metrics match: {res1['accuracy'] == res2['accuracy']} and {res1['sensitivity'] == res2['sensitivity']}")
