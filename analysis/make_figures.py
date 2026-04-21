"""Generate figures/pred_scatter.pdf for the paper."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# ---- data -------------------------------------------------------------------
MODELS = [
    ("EchoNet R(2+1)D", "EchoNet-Dynamic-Model", "{ds}_ef_predictions.csv"),
    ("EchoCoTr",        "EchoCoTr/output_echocotr", "{ds}_preds.csv"),
    ("PanEcho",         "PanEcho/output_probe",      "{ds}_preds.csv"),
    ("EchoPrime",       "EchoPrime/output_probe",    "{ds}_preds.csv"),
]

def load(base, pattern, dataset):
    return pd.read_csv(f"{base}/{pattern.format(ds=dataset)}")

DATASETS = [
    ("CAMUS 4CH",        "camus",     (5, 75),  "GT EF (%)"),
    ("EchoNet-Pediatric","pediatric", (20, 90), "GT EF (%)"),
]

# ---- plot -------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=False, sharey=False)
fig.subplots_adjust(hspace=0.38, wspace=0.3)

COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

for row, (ds_name, ds_key, xlim, xlabel) in enumerate(DATASETS):
    for col, (model_name, base, pattern) in enumerate(MODELS):
        ax = axes[row, col]
        try:
            df = load(base, pattern, ds_key)
            gt   = df["GT_EF"].values
            pred = df["Pred_EF"].values
        except FileNotFoundError:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="gray")
            ax.set_title(model_name, fontsize=9, fontweight="bold")
            continue

        mae  = np.abs(gt - pred).mean()
        r2   = 1 - ((gt - pred)**2).sum() / ((gt - gt.mean())**2).sum()

        # ±5 band
        xs = np.linspace(xlim[0], xlim[1], 100)
        ax.fill_between(xs, xs - 5, xs + 5, alpha=0.08, color=COLORS[col])
        # diagonal
        ax.plot(xs, xs, "k--", lw=0.8, alpha=0.5)
        # scatter
        ax.scatter(gt, pred, s=18, alpha=0.7, color=COLORS[col], linewidths=0)

        ax.set_xlim(xlim); ax.set_ylim(xlim)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Pred EF (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.text(0.04, 0.95, f"MAE={mae:.1f}\nR²={r2:.3f}",
                transform=ax.transAxes, fontsize=7.5, va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

        if row == 0:
            ax.set_title(model_name, fontsize=9, fontweight="bold")
        if col == 0:
            ax.set_ylabel(f"{ds_name}\nPred EF (%)", fontsize=8)

fig.suptitle("Predicted vs. Ground-Truth LVEF: Zero-Shot Baseline",
             fontsize=11, fontweight="bold", y=1.01)

plt.savefig(OUT / "pred_scatter.pdf", bbox_inches="tight", dpi=150)
plt.savefig(OUT / "pred_scatter.png", bbox_inches="tight", dpi=150)
print("Saved figures/pred_scatter.pdf")

# ---- Figure 2: CAMUS few-shot improvement bar chart ------------------------
fig2, ax2 = plt.subplots(figsize=(7, 4))

ks = [0, 1, 5, 10, 20, 50]
data = {
    "EchoCoTr+DR":     [13.18, 13.52, 10.62, 10.32, 10.09, 9.96],
    "EchoPrime+Probe": [ 9.02, 12.97,  9.71,  9.31,  8.98, 8.81],
    "PanEcho+DR-Probe":[ 9.87, 13.65, 10.70, 10.37, 10.13,10.00],
}
colors2 = {"EchoCoTr+DR": "#FF9800",
           "EchoPrime+Probe": "#9C27B0",
           "PanEcho+DR-Probe": "#2196F3"}
markers = {"EchoCoTr+DR": "o", "EchoPrime+Probe": "s", "PanEcho+DR-Probe": "^"}

for name, maes in data.items():
    ax2.plot(ks, maes, marker=markers[name], color=colors2[name],
             label=name, lw=2, ms=7)

ax2.axhline(9.02, color="#9C27B0", lw=0.8, ls=":", alpha=0.5)
ax2.set_xlabel("Number of CAMUS support examples (k)", fontsize=10)
ax2.set_ylabel("CAMUS MAE (EF %)", fontsize=10)
ax2.set_title("Few-Shot Bias Calibration on CAMUS\n(support from CAMUS training split)",
              fontsize=10, fontweight="bold")
ax2.set_xticks(ks)
ax2.legend(fontsize=8, loc="upper right")
ax2.set_ylim(7, 15)
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "fewshot_camus.pdf", bbox_inches="tight", dpi=150)
plt.savefig(OUT / "fewshot_camus.png", bbox_inches="tight", dpi=150)
print("Saved figures/fewshot_camus.pdf")
