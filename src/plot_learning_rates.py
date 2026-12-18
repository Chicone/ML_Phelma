#!/usr/bin/env python3
"""Plot N2VD S212 learning-rate comparison from three training.csv files.

Example, from FMD_Student_Patches:
    python plot_learning_rates_fixed.py --window 15 --start-epoch 50
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # save PDF/PNG without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = [
    (r"$10^{-3}$", "deep3_wide32_s212_N2VD"),
    (r"$3\times10^{-4}$", "deep3_wide32_s212_lr3e-4_N2VD"),
    (r"$10^{-4}$", "deep3_wide32_s212_lr1e-4_N2VD"),
]
COLUMNS = ["epoch", "training_mse", "validation_psnr", "validation_ssim"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory containing experiment folders")
    parser.add_argument("--window", type=int, default=15, help="Moving-average window")
    parser.add_argument("--start-epoch", type=int, default=50, help="First epoch displayed (1 shows full training)")
    parser.add_argument("--output", type=Path, default=None, help="Output PDF (a PNG is saved alongside)")
    args = parser.parse_args()
    if args.window < 1 or args.start_epoch < 1:
        parser.error("--window and --start-epoch must be positive")

    root = args.root.expanduser().resolve()
    if not (root / RUNS[0][1]).is_dir() and (root / 'FMD_Student_Patches' / RUNS[0][1]).is_dir():
        root = root / 'FMD_Student_Patches'
    data_sets = []
    for label, folder in RUNS:
        path = root / folder / "training.csv"
        if not path.is_file():
            parser.error(f"Cannot find {path}. Run this from FMD_Student_Patches or pass --root '/full/path/to/FMD_Student_Patches'.")
        df = pd.read_csv(path)
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            parser.error(f"Missing columns in {path}: {missing}")
        for c in COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=COLUMNS).sort_values("epoch")
        if df.empty:
            parser.error(f"No usable training rows in {path}")
        data_sets.append((label, folder, df))
        print(f"Loaded {len(df)} epochs: {path}")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.2))
    metrics = [
        ("training_mse", "Training MSE"),
        ("validation_psnr", "Validation PSNR (dB)"),
        ("validation_ssim", "Validation SSIM"),
    ]
    shown_values = {c: [] for c, _ in metrics}
    for label, folder, df in data_sets:
        shown = df[df.epoch >= args.start_epoch]
        if shown.empty:
            parser.error(f"No epochs at or after {args.start_epoch} in {folder}")
        for ax, (column, ylabel) in zip(axes, metrics):
            trend = df[column].rolling(args.window, center=True, min_periods=1).mean()
            subset = df.epoch >= args.start_epoch
            (line,) = ax.plot(df.loc[subset, 'epoch'], trend.loc[subset], lw=1.8, label=label)
            ax.plot(df.loc[subset, 'epoch'], df.loc[subset, column], lw=0.5,
                    alpha=0.18, color=line.get_color())
            shown_values[column].extend(trend.loc[subset].tolist())
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.22)
    axes[0].set_yscale("log")

    # Tight validation axes, so small but scientifically meaningful changes are visible.
    for ax, key in [(axes[1], 'validation_psnr'), (axes[2], 'validation_ssim')]:
        arr = np.asarray(shown_values[key], dtype=float)
        low, high = float(np.nanmin(arr)), float(np.nanmax(arr))
        pad = max((high - low) * 0.1, 0.05 if key == 'validation_psnr' else 0.001)
        ax.set_ylim(low - pad, high + pad)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.7)

    output = args.output or (root.parent / "Figures" / "learning_rate_comparison_N2VD.pdf")
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix('.png'), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    print(f"Saved: {output.with_suffix('.png')}")
    print("\nBest raw validation PSNR over ALL epochs:")
    for label, folder, df in data_sets:
        row = df.loc[df.validation_psnr.idxmax()]
        print(f"  {label}: {row.validation_psnr:.3f} dB at epoch {int(row.epoch)}, SSIM {row.validation_ssim:.4f}")
    print("Note: Comparing smoothness requires inspecting raw fluctuations; a smoothed curve alone cannot establish that.")


if __name__ == '__main__':
    main()
