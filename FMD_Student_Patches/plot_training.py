import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("csv_file")
args = parser.parse_args()

fig, axes = plt.subplots(3, 1, figsize=(4, 9))
fig.suptitle(Path(args.csv_file).parent.name, fontsize=16)

def update(frame):

    data = pd.read_csv(args.csv_file)

    # Moving averages
    window = 25
    psnr_avg = data["validation_psnr"].rolling(window).mean()
    ssim_avg = data["validation_ssim"].rolling(window).mean()

    for ax in axes:
        ax.clear()

    # Training MSE
    axes[0].plot(data["epoch"], data["training_mse"], marker="o")
    axes[0].set_yscale("log")
    axes[0].set_title("Training MSE")
    axes[0].set_ylabel("MSE")

    # Validation PSNR
    axes[1].plot(data["epoch"], data["validation_psnr"], marker="o")
    axes[1].plot(data["epoch"], psnr_avg, color="orange",
                 label="Moving average")

    if psnr_avg.notna().any():
        axes[1].axhline(psnr_avg.max(), color="red", linestyle="--",
                        label=f"Max average: {psnr_avg.max():.3f}")

    best_epoch_psnr = data.loc[psnr_avg.idxmax(), "epoch"]

    axes[1].axvline(best_epoch_psnr, color="red", linestyle="--",
                    label=f"Best epoch: {best_epoch_psnr}")

    axes[1].set_title("Validation PSNR")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].legend()
    axes[1].set_ylim(0, 40)

    # Validation SSIM
    axes[2].plot(data["epoch"], data["validation_ssim"], marker="o")
    axes[2].plot(data["epoch"], ssim_avg, color="orange",
                 label="Moving average")

    if ssim_avg.notna().any():
        axes[2].axhline(ssim_avg.max(), color="red", linestyle="--",
                        label=f"Max average: {ssim_avg.max():.4f}")

    best_epoch_ssim = data.loc[ssim_avg.idxmax(), "epoch"]

    axes[2].axvline(best_epoch_ssim, color="red", linestyle="--",
                    label=f"Best epoch: {best_epoch_ssim}")

    axes[2].set_title("Validation SSIM")
    axes[2].set_ylabel("SSIM")
    axes[2].legend()
    axes[2].set_ylim(0, 1)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True)

    fig.tight_layout()

animation = FuncAnimation(fig, update, interval=20000,
                          cache_frame_data=False)

plt.show()