
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
from pathlib import Path
from matplotlib.animation import FuncAnimation

window = 5
refresh_interval = 1000_000  # milliseconds
show_labels = True
show_lines = False

disabled_architectures = [
    "deep1",
    # "deep3",
    "deep4",
    "deep5",
    "deep2_wide8",
    "deep2_wide16",
    "deep2_wide64",
]

disabled_methods = ["N2VM", "N2VS", "N2VAD", "N2VATD"]

disabled_experiments = [
    ("deep1", "N2V"),
    # ("deep2", "baseline"),
]

# disabled_architectures = []
# disabled_methods = []
# disabled_experiments = []

architectures = [
    "deep1",
    "deep2",
    "deep3",
    "deep4",
    "deep5",

    "deep2_wide8",
    "deep2_wide16",
    "deep2_wide32",
    "deep2_wide64",

    "deep3_wide8",
    "deep3_wide16",
    "deep3_wide32",
    "deep3_wide64",

    "deep2_wide32_hybrid",
    "deep2_wide32_s12",
    "deep2_wide32_stride1",

    "deep3_wide32_hybrid",
    "deep3_wide32_s212",
    "deep3_wide32_s122",
    "deep3_wide32_stride1",

    "unet_deep2_wide32",
    "unet_deep3_wide32",
    "unet_deep3_wide32_hybrid",
]

methods = [
    "baseline",
    "N2V",
    "N2VM",
    "N2VS",
    "N2VD",
    "N2VMD",
    "N2VAD",
    "N2VATD",
]

colors = {
    "baseline": "gray",
    "N2V": "blue",
    "N2VM": "green",
    "N2VS": "darkorange",
    "N2VD": "purple",
    "N2VMD": "crimson",
    "N2VAD": "teal",
    "N2VATD": "magenta"
}

markers = {
    "deep1": "v",
    "deep2": "o",
    "deep3": "s",
    "deep4": "^",
    "deep5": "D",

    "deep2_wide8": "*",
    "deep2_wide16": "P",
    "deep2_wide32": "X",
    "deep2_wide64": "h",

    "deep3_wide8": "*",
    "deep3_wide16": "P",
    "deep3_wide32": "p",
    "deep3_wide64": "h",

    "deep2_wide32_hybrid": "D",
    "deep2_wide32_s12": "1",
    "deep2_wide32_stride1": "d",

    "deep3_wide32_hybrid": "<",
    "deep3_wide32_s212": "2",
    "deep3_wide32_s122": "3",
    "deep3_wide32_stride1": ">",

    "unet_deep2_wide32": "H",
    "unet_deep3_wide32": "8",
    "unet_deep3_wide32_hybrid": ">",
}

fig, ax = plt.subplots(figsize=(9, 7))


def update(frame):

    ax.clear()
    texts = []

    for method in methods:

        has_results = False

        if method in disabled_methods:
            continue

        psnr_values = []
        ssim_values = []

        for architecture in architectures:

            if architecture in disabled_architectures:
                continue

            if (architecture, method) in disabled_experiments:
                continue

            # Determine the directory name
            if architecture == "deep2":
                folder = "baseline"
            else:
                folder = architecture

            if method != "baseline":
                folder = f"{folder}_{method}"

            path = Path(folder) / "training.csv"

            # Skip experiments that do not exist yet
            if not path.exists():
                continue

            # Read experimental results
            try:
                df = pd.read_csv(path)

            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                OSError
            ):
                continue

            # Check that validation metrics are available
            required_columns = {
                "validation_psnr",
                "validation_ssim"
            }

            if not required_columns.issubset(df.columns):
                continue

            if len(df) < window:
                continue

            # Calculate centred moving averages
            psnr = df["validation_psnr"].rolling(
                window, center=True
            ).mean()

            ssim = df["validation_ssim"].rolling(
                window, center=True
            ).mean()

            if not psnr.notna().any():
                continue

            # Find the epoch of maximum smoothed PSNR
            best_idx = psnr.idxmax()

            # Extract both metrics at the same epoch
            best_psnr = psnr.loc[best_idx]
            best_ssim = ssim.loc[best_idx]

            if pd.isna(best_ssim):
                continue

            if "_wide" not in architecture:
                psnr_values.append(best_psnr)
                ssim_values.append(best_ssim)

            # Plot individual configuration
            has_results = True

            ax.scatter(
                best_psnr,
                best_ssim,
                color=colors[method],
                marker=markers[architecture],
                s=100
            )

            # Label each point with its architecture
            if show_labels:

                label = architecture

                # label = architecture.replace(
                #     "deep", "d"
                # ).replace("wide", "w")

                texts.append(
                    ax.text(
                        best_psnr,
                        best_ssim,
                        label,
                        color=colors[method],
                        fontsize=10
                    )
                )

        # Connect depth configurations
        if psnr_values and show_lines:

            ax.plot(
                psnr_values,
                ssim_values,
                color=colors[method],
                linestyle="--",
                alpha=0.6,
                label=method
            )

        elif has_results:

            ax.plot(
                [], [],
                color=colors[method],
                linestyle="none",
                marker="o",
                label=method
            )

    ax.set_xlabel("Maximum smoothed PSNR (dB)")
    ax.set_ylabel("Smoothed SSIM at maximum PSNR")
    ax.set_title("Denoising performance across architectures")

    if ax.get_legend_handles_labels()[0]:
        ax.legend(title="Method")

    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.subplots_adjust(right=0.82)

    if show_labels:

        adjust_text(
            texts,
            ax=ax,
            arrowprops=dict(
                arrowstyle="-",
                color="gray",
                lw=0.5
            )
        )

    fig.savefig("denoising_performance.pdf")


# Generate the initial plot
update(0)

# Automatically refresh the plot
animation = FuncAnimation(
    fig,
    update,
    interval=refresh_interval,
    cache_frame_data=False
)

plt.show()
