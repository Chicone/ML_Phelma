"""Create report-ready training curves for AE, N2V, N2VD at LR = 3e-4.

Run from FMD_Student_Patches after copying this script there:
    python make_learning_curves_lr3e-4.py
    python make_learning_curves_lr3e-4.py --window 25

Produces ../Figures/learning_curves_lr3e-4.pdf and ../Figures/learning_curves_lr3e-4.png
(in the report Figures directory, one level above FMD_Student_Patches).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RUNS = {
    "AE": "deep3_wide32_s212_lr3e-4",
    "N2V": "deep3_wide32_s212_lr3e-4_N2V",
    "N2VD": "deep3_wide32_s212_lr3e-4_N2VD",
}
REQUIRED = {"epoch", "training_mse", "validation_psnr"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent,
        help="Path to FMD_Student_Patches (default: script directory)",
    )
    parser.add_argument(
        "--window", type=int, default=15,
        help="Centered moving-average window in epochs; plot also shows raw values",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("../Figures/learning_curves_lr3e-4.pdf"),
        help="Output PDF (a matching PNG is also saved)",
    )
    args = parser.parse_args()

    if args.window < 1:
        parser.error("--window must be >= 1")

    data_by_method = {}
    for method, folder in RUNS.items():
        csv_path = args.root / folder / "training.csv"
        if not csv_path.is_file():
            parser.error(f"Missing {csv_path}")
        data = pd.read_csv(csv_path)
        missing = REQUIRED - set(data.columns)
        if missing:
            parser.error(f"{csv_path} is missing columns: {', '.join(sorted(missing))}")
        data = data.sort_values("epoch").dropna(subset=list(REQUIRED))
        if data.empty:
            parser.error(f"No usable training data in {csv_path}")
        data_by_method[method] = data

    # The same Matplotlib color cycle is used consistently across panels.
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax_psnr, ax_loss) = plt.subplots(1, 2, figsize=(7.1, 2.65), sharex=True)

    for i, (method, data) in enumerate(data_by_method.items()):
        color = colors[i % len(colors)]
        epoch = data["epoch"]
        val = data["validation_psnr"]
        mse = data["training_mse"]
        smooth_psnr = val.rolling(args.window, center=True, min_periods=1).mean()
        smooth_loss = mse.rolling(args.window, center=True, min_periods=1).mean()

        ax_psnr.plot(epoch, val, linewidth=0.6, alpha=0.2, color=color)
        ax_psnr.plot(epoch, smooth_psnr, linewidth=1.6, color=color, label=method)
        ax_loss.plot(epoch, mse, linewidth=0.6, alpha=0.2, color=color)
        ax_loss.plot(epoch, smooth_loss, linewidth=1.6, color=color, label=method)

        best = val.idxmax()
        print(f"{method:4s}  best raw PSNR = {val.loc[best]:.3f} dB  "
              f"(epoch {int(epoch.loc[best])})")

    ax_psnr.set_title("(a) Validation PSNR", loc="left", fontsize=9)
    ax_psnr.set_ylabel("PSNR (dB)")
    ax_loss.set_title("(b) Training MSE", loc="left", fontsize=9)
    ax_loss.set_ylabel("Mean squared error (log scale)")
    ax_loss.set_yscale("log")

    for ax in (ax_psnr, ax_loss):
        ax.set_xlabel("Epoch")
        ax.grid(True, linewidth=0.35, alpha=0.3)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # One legend across the top avoids obscuring the curves.
    handles, labels = ax_psnr.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=8.5)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.77, bottom=0.22, wspace=0.32)

    output = args.output if args.output.is_absolute() else args.root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    print(f"Saved: {output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
