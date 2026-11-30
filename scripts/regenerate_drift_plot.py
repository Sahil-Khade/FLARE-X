"""Regenerates experiments/v2/drift_diagnostics.png from raw experiments/v2/drift_diagnostics.json data."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
json_path = ROOT_DIR / "experiments" / "v2" / "drift_diagnostics.json"
png_path = ROOT_DIR / "experiments" / "v2" / "drift_diagnostics.png"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

def extract_series(diag_list):
    rounds = []
    honest_b_mean = []
    honest_b_std = []
    att_3_b = []
    att_7_b = []
    honest_l_mean = []
    honest_l_std = []
    att_3_l = []
    att_7_l = []

    for d in diag_list:
        rounds.append(d["round"])
        clients = d["clients"]
        h_b = [v["blended_cos_to_median"] for cid, v in clients.items() if not v["is_attacker"]]
        h_l = [v["l2_norm"] for cid, v in clients.items() if not v["is_attacker"]]

        honest_b_mean.append(float(np.mean(h_b)))
        honest_b_std.append(float(np.std(h_b)))
        att_3_b.append(clients["3"]["blended_cos_to_median"])
        att_7_b.append(clients["7"]["blended_cos_to_median"])

        honest_l_mean.append(float(np.mean(h_l)))
        honest_l_std.append(float(np.std(h_l)))
        att_3_l.append(clients["3"]["l2_norm"])
        att_7_l.append(clients["7"]["l2_norm"])

    return {
        "rounds": rounds,
        "honest_b_mean": np.array(honest_b_mean),
        "honest_b_std": np.array(honest_b_std),
        "att_3_b": np.array(att_3_b),
        "att_7_b": np.array(att_7_b),
        "honest_l_mean": np.array(honest_l_mean),
        "honest_l_std": np.array(honest_l_std),
        "att_3_l": np.array(att_3_l),
        "att_7_l": np.array(att_7_l),
    }

s_def = extract_series(data["defended"]["diagnostics"])
s_off = extract_series(data["screening_off"]["diagnostics"])

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
fig.suptitle("AntiFLearning Drift Diagnostics (Seed 42: Defended vs Screening-Off)", fontsize=14, fontweight="bold")

# Plot 1: Defended - Blended Cosine
ax = axes[0, 0]
ax.plot(s_def["rounds"], s_def["honest_b_mean"], label="Honest Mean", color="#1f77b4", lw=2)
ax.fill_between(s_def["rounds"], s_def["honest_b_mean"] - s_def["honest_b_std"], s_def["honest_b_mean"] + s_def["honest_b_std"], alpha=0.25, color="#1f77b4", label="Honest ±1 Std")
ax.plot(s_def["rounds"], s_def["att_3_b"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
ax.plot(s_def["rounds"], s_def["att_7_b"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
ax.axhline(0.0, color="gray", linestyle="-.", alpha=0.7, label="Rejection Threshold (0.0)")
ax.set_title("Defended: Blended Cosine to Median vs Round\n(Attackers drift >0 after R2; quarantined by persistent gate)", fontsize=10, fontweight="semibold")
ax.set_ylabel("Blended Cosine")
ax.set_ylim(-0.6, 1.0)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right")

# Plot 2: Screening-Off - Blended Cosine
ax = axes[0, 1]
ax.plot(s_off["rounds"], s_off["honest_b_mean"], label="Honest Mean", color="#1f77b4", lw=2)
ax.fill_between(s_off["rounds"], s_off["honest_b_mean"] - s_off["honest_b_std"], s_off["honest_b_mean"] + s_off["honest_b_std"], alpha=0.25, color="#1f77b4", label="Honest ±1 Std")
ax.plot(s_off["rounds"], s_off["att_3_b"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
ax.plot(s_off["rounds"], s_off["att_7_b"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
ax.axhline(0.0, color="gray", linestyle="-.", alpha=0.7)
ax.set_title("Screening-Off (Attacked): Blended Cosine to Median vs Round\n(Poisoned model causes honest/attacker separation to remain negative)", fontsize=10, fontweight="semibold")
ax.set_ylim(-0.8, 1.0)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower right")

# Plot 3: Defended - Update L2 Norm
ax = axes[1, 0]
ax.plot(s_def["rounds"], s_def["honest_l_mean"], label="Honest Mean", color="#2ca02c", lw=2)
ax.fill_between(s_def["rounds"], s_def["honest_l_mean"] - s_def["honest_l_std"], s_def["honest_l_mean"] + s_def["honest_l_std"], alpha=0.25, color="#2ca02c", label="Honest ±1 Std")
ax.plot(s_def["rounds"], s_def["att_3_l"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
ax.plot(s_def["rounds"], s_def["att_7_l"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
ax.set_title("Defended: Update L2 Norm vs Round\n(Honest norm falls as model converges; attacker norm stays elevated)", fontsize=10, fontweight="semibold")
ax.set_xlabel("Communication Round")
ax.set_ylabel("L2 Norm ||Delta_w||")
ax.set_ylim(0.5, 3.8)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="upper right")

# Plot 4: Screening-Off - Update L2 Norm
ax = axes[1, 1]
ax.plot(s_off["rounds"], s_off["honest_l_mean"], label="Honest Mean", color="#2ca02c", lw=2)
ax.fill_between(s_off["rounds"], s_off["honest_l_mean"] - s_off["honest_l_std"], s_off["honest_l_mean"] + s_off["honest_l_std"], alpha=0.25, color="#2ca02c", label="Honest ±1 Std")
ax.plot(s_off["rounds"], s_off["att_3_l"], label="Attacker H4 (CID 3)", color="#d62728", lw=2, linestyle="--")
ax.plot(s_off["rounds"], s_off["att_7_l"], label="Attacker H8 (CID 7)", color="#ff7f0e", lw=2, linestyle=":")
ax.set_title("Screening-Off (Attacked): Update L2 Norm vs Round", fontsize=10, fontweight="semibold")
ax.set_xlabel("Communication Round")
ax.set_ylim(0.5, 3.8)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig(png_path, dpi=300)
plt.close()
print(f"Successfully generated: {png_path}")
