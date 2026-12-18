
import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "AE": "deep3_wide32_s212",
    "N2V": "deep3_wide32_s212_N2V",
    "N2VD": "deep3_wide32_s212_N2VD",
}

COLORS = {
    "AE": "tab:blue",
    "N2V": "tab:orange",
    "N2VD": "tab:green",
}

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--window", type=int, default=15)
parser.add_argument("--height", type=float, default=2.0)
args = parser.parse_args()

if args.window < 1:
    parser.error("--window must be positive")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
})

fig, axes = plt.subplots(
    1, 3,
    figsize=(7.1, args.height),
    sharex=True
)

metrics = [
    ("training_mse", "MSE"),
    ("validation_psnr", "PSNR (dB)"),
    ("validation_ssim", "SSIM"),
]

for ax, (metric, ylabel) in zip(axes, metrics):
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.20, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_yscale("log")

for name, folder in RUNS.items():

    csv_path = ROOT / folder / "training.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    data = pd.read_csv(csv_path)
    data = data.sort_values("epoch")

    epochs = data["epoch"]
    color = COLORS[name]

    for ax, (metric, _) in zip(axes, metrics):

        raw = data[metric]

        smooth = raw.rolling(
            args.window,
            center=True,
            min_periods=1
        ).mean()

        # Raw measurements
        ax.plot(
            epochs, raw,
            color=color,
            alpha=0.18,
            linewidth=0.5
        )

        # Smoothed curve
        ax.plot(
            epochs, smooth,
            color=color,
            linewidth=1.5
        )

fig.subplots_adjust(
    left=0.085,
    right=0.985,
    bottom=0.27,
    top=0.96,
    wspace=0.34
)

output_dir = ROOT.parent / "Figures"
output_dir.mkdir(parents=True, exist_ok=True)

filename = "learning_curves_S212_1e-3_compact"

fig.savefig(
    output_dir / f"{filename}.pdf",
    bbox_inches="tight",
    pad_inches=0.02
)

fig.savefig(
    output_dir / f"{filename}.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02
)

plt.close(fig)

print(f"Saved to {output_dir}/{filename}.pdf")
