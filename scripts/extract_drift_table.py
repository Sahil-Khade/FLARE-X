import json
import numpy as np

with open("experiments/v2/drift_diagnostics.json", "r") as f:
    data = json.load(f)

for run_type in ["defended", "screening_off"]:
    print(f"\n==================== {run_type.upper()} ====================")
    diag = data[run_type]["diagnostics"]
    print("Round | Honest Mean Cos | Honest Std Cos | Attacker 3 Cos | Attacker 7 Cos | Attacker 3 L2 | Attacker 7 L2 | Honest Mean L2")
    for r_entry in diag:
        rnd = r_entry["round"]
        clients = r_entry["clients"]
        honest_cos = [c["blended_cos_to_median"] for cid, c in clients.items() if not c["is_attacker"]]
        honest_l2 = [c["l2_norm"] for cid, c in clients.items() if not c["is_attacker"]]
        att3 = clients["3"]
        att7 = clients["7"]
        h_mean_cos = float(np.mean(honest_cos))
        h_std_cos = float(np.std(honest_cos, ddof=1))
        h_mean_l2 = float(np.mean(honest_l2))
        print(f"  {rnd:2d}  |     {h_mean_cos:.4f}     |     {h_std_cos:.4f}    |     {att3['blended_cos_to_median']:.4f}     |     {att7['blended_cos_to_median']:.4f}     |    {att3['l2_norm']:.4f}   |    {att7['l2_norm']:.4f}   |     {h_mean_l2:.4f}")

print("\n--- DEFENDED: Attackers cos_to_honest_mean vs cos_to_median ---")
for r_entry in data["defended"]["diagnostics"]:
    rnd = r_entry["round"]
    c3 = r_entry["clients"]["3"]
    c7 = r_entry["clients"]["7"]
    print(f"R{rnd:2d}: Att3 to median={c3['blended_cos_to_median']:+.4f}, to honest_mean={c3['cos_to_honest_mean']:+.4f} | Att7 to median={c7['blended_cos_to_median']:+.4f}, to honest_mean={c7['cos_to_honest_mean']:+.4f}")
