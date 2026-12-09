"""Training curves for the README from Ultralytics results.csv files.

    python tools/plot_training.py weights/thermal_results.csv weights/rgb_results.csv weights/panels_results.csv --out assets/training_curves.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+")
ap.add_argument("--labels", nargs="*", default=None)
ap.add_argument("--out", default="assets/training_curves.png")
a = ap.parse_args()

plt.style.use("dark_background")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=130)
colors = ["#f59e0b", "#22d3ee", "#34d399", "#f472b6"]
for i, f in enumerate(a.csv):
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    lab = a.labels[i] if a.labels else Path(f).stem.replace("_results", "")
    m50 = "metrics/mAP50(M)" if "metrics/mAP50(M)" in df else "metrics/mAP50(B)"
    loss = "val/seg_loss" if "val/seg_loss" in df else "val/box_loss"
    axes[0].plot(df["epoch"], df[m50], color=colors[i], lw=2, label=f"{lab} ({m50.split('(')[1][0]})")
    axes[1].plot(df["epoch"], df[loss], color=colors[i], lw=2, label=lab)
axes[0].set_title("Validation mAP@50")
axes[1].set_title("Validation loss (box / mask, log scale)")
axes[1].set_yscale("log")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.patch.set_facecolor("#0b0f18")
for ax in axes:
    ax.set_facecolor("#0b0f18")
plt.tight_layout()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(a.out, facecolor=fig.get_facecolor())
print(a.out)
