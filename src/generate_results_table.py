import pandas as pd
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--window",
    type=int,
    default=5,
    help="Moving average window size (1 = no smoothing)"
)
args = parser.parse_args()
window = args.window

if window < 1:
    parser.error("--window must be at least 1")

results = []

for path in sorted(Path("../FMD_Student_Patches").glob("*/training.csv")):

    df = pd.read_csv(path)

    # Skip files without validation metrics
    if not {"validation_psnr", "validation_ssim"}.issubset(df.columns):
        continue

    if len(df) < window:
        continue

    # Calculate centred moving averages
    psnr = df["validation_psnr"].rolling(window, center=True).mean()
    ssim = df["validation_ssim"].rolling(window, center=True).mean()

    # Find maximum smoothed PSNR
    best_idx = psnr.idxmax()

    results.append({
        "experiment": path.parent.name,
        "epoch": int(df.loc[best_idx, "epoch"]),
        "psnr": psnr.loc[best_idx],
        "ssim": ssim.loc[best_idx]
    })

results = pd.DataFrame(results)

print(results.to_string(index=False))