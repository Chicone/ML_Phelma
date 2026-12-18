"""Train a small reconstruction baseline and evaluate full validation views."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from noise2void import (
    mask_pixels,
    masked_mse,
    predict_noise2void,
    mask_pixels_directional,
    mask_pixels_adaptive
)

ROOT = Path(__file__).resolve().parent

class UNetDeep2Wide32(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

        # Decoder
        self.dec1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.dec2 = nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # Encoder
        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))

        # Decoder
        d1 = self.relu(self.dec1(e2))

        # Skip connection
        d1 = torch.cat([d1, e1], dim=1)

        return self.sigmoid(self.dec2(d1))

class UNetDeep3Wide32(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Conv2d(1, 32, 3, 2, 1)
        self.enc2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.enc3 = nn.Conv2d(64, 128, 3, 2, 1)

        # Decoder
        self.dec1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.dec2 = nn.ConvTranspose2d(128, 32, 4, 2, 1)
        self.dec3 = nn.ConvTranspose2d(64, 1, 4, 2, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))
        e3 = self.relu(self.enc3(e2))

        d1 = self.relu(self.dec1(e3))
        d1 = torch.cat([d1, e2], dim=1)

        d2 = self.relu(self.dec2(d1))
        d2 = torch.cat([d2, e1], dim=1)

        return self.sigmoid(self.dec3(d2))

class UNetDeep3Wide32S212(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Conv2d(1, 32, 3, 2, 1)
        self.enc2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.enc3 = nn.Conv2d(64, 128, 3, 2, 1)

        # Decoder
        self.dec1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.dec2 = nn.Conv2d(128, 32, 3, 1, 1)
        self.dec3 = nn.ConvTranspose2d(64, 1, 4, 2, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))
        e3 = self.relu(self.enc3(e2))

        d1 = self.relu(self.dec1(e3))
        d1 = torch.cat([d1, e2], dim=1)

        d2 = self.relu(self.dec2(d1))
        d2 = torch.cat([d2, e1], dim=1)

        return self.sigmoid(self.dec3(d2))

class UNetDeep3Wide32Hybrid(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Conv2d(1, 32, 3, 2, 1)
        self.enc2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.enc3 = nn.Conv2d(64, 128, 3, 1, 1)

        # Decoder
        self.dec1 = nn.Conv2d(128, 64, 3, 1, 1)
        self.dec2 = nn.ConvTranspose2d(128, 32, 4, 2, 1)
        self.dec3 = nn.ConvTranspose2d(64, 1, 4, 2, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        e1 = self.relu(self.enc1(x))
        e2 = self.relu(self.enc2(e1))
        e3 = self.relu(self.enc3(e2))

        d1 = self.relu(self.dec1(e3))
        d1 = torch.cat([d1, e2], dim=1)

        d2 = self.relu(self.dec2(d1))
        d2 = torch.cat([d2, e1], dim=1)

        return self.sigmoid(self.dec3(d2))

class Patches(Dataset):
    def __init__(self):
        self.files = sorted((ROOT / "train/patches/noisy").glob("*/*/*.png"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return torch.from_numpy(np.array(image, dtype=np.float32)[None] / 255)

def make_model_deep_1():
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid()
    )

def make_model_baseline():
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def make_model_deep2_wide8():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 8, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 16, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep2_wide16():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 16, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep2_wide32():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep2_wide32_hybrid():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, stride=2, padding=1),
        nn.ReLU(),

        nn.Conv2d(32, 64, 3, stride=1, padding=1),
        nn.ReLU(),

        nn.Conv2d(64, 32, 3, stride=1, padding=1),
        nn.ReLU(),

        nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep2_wide32_s12():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 1, 3, 1, 1),
        nn.Sigmoid()
    )


def make_model_deep3_wide32_s212():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(128, 64, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(64, 32, 3, 1, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 1, 4, 2, 1),
        nn.Sigmoid()
    )


def make_model_deep3_wide32_s122():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(128, 64, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 1, 3, 1, 1),
        nn.Sigmoid()
    )

def make_model_deep2_wide32_stride1():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 32, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=1, padding=1),
        nn.ReLU(),

        # Decoder
        nn.Conv2d(64, 32, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 1, 3, stride=1, padding=1),
        nn.Sigmoid()
    )

def make_model_deep3_wide32_hybrid():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=1, padding=1),
        nn.ReLU(),

        # Decoder
        nn.Conv2d(128, 64, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep3_wide32_stride1():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 32, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=1, padding=1),
        nn.ReLU(),

        # Decoder
        nn.Conv2d(128, 64, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 32, 3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 1, 3, stride=1, padding=1),
        nn.Sigmoid()
    )

def make_model_deep2_wide64():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep_3():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def make_model_deep3_wide8():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 8, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 16, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep3_wide16():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 16, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep3_wide64():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(128, 256, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep3_wide32():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),
        nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        nn.Sigmoid()
    )

def make_model_deep_4():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def make_model_deep_5():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),

        # Decoder
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def make_model_flat_128():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),

        # Latent representation
        nn.Flatten(),
        nn.Linear(8 * 32 * 32, 128), nn.ReLU(),

        # Decoder
        nn.Linear(128, 8 * 32 * 32), nn.ReLU(),
        nn.Unflatten(1, (8, 32, 32)),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def make_model_deep_3_flat_16():
    return nn.Sequential(
        # Encoder
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),

        # Bottleneck
        nn.Flatten(),
        nn.Linear(16 * 16 * 16, 16), nn.ReLU(),

        # Decoder
        nn.Linear(16, 16 * 16 * 16), nn.ReLU(),
        nn.Unflatten(1, (16, 16, 16)),
        nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 4, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(4, 1, 4, 2, 1), nn.Sigmoid(),
    )

def read_view(path):
    with Image.open(path) as image:
        return np.array(image, dtype=np.float32) / 255


def predict_tiles(model, image, method):
    """Apply the same network to 16 nonoverlapping tiles and reassemble."""
    result = np.empty_like(image)
    with torch.no_grad():
        for y in range(0, 512, 128):
            for x in range(0, 512, 128):
                tile = torch.from_numpy(image[y:y+128, x:x+128][None, None])
                if method in ["baseline", "N2V", "N2VD", "N2VAD"]:
                    result[y:y+128, x:x+128] = model(tile)[0, 0].numpy()
                elif method == "N2VM":
                    result[y:y+128, x:x+128] = predict_noise2void(model, tile)[0, 0].numpy()
                elif method == "N2VS":
                    result[y:y+128, x:x+128] = predict_noise2void(
                        model, tile, structured=True)[0, 0].numpy()
                elif method == "N2VMD":
                    result[y:y + 128, x:x + 128] = predict_noise2void(
                        model, tile, directional=True
                    )[0, 0].numpy()
                #result[y:y+128, x:x+128] = model(tile)[0, 0].numpy()
    return result

# We get the validation out of main() into a separate funciton so we can call it
# after every epoch and plot the validation curves
def validate(model, method):

    model.eval()
    rows = []
    noisy_files = sorted((ROOT / "val/full/noisy").glob("*/*/*.png"))

    for path in noisy_files:
        relative = path.relative_to(ROOT / "val/full/noisy")
        reference_path = ROOT / "val/full/reference" / relative
        noisy, reference = read_view(path), read_view(reference_path)
        prediction = predict_tiles(model, noisy, method)

        for name, image in (("noisy", noisy), (method, prediction)):
            rows.append((relative.as_posix(), name,
                         peak_signal_noise_ratio(reference, image, data_range=1.0),
                         structural_similarity(reference, image, data_range=1.0)))

    scores = np.array([(psnr, ssim) for _, name, psnr, ssim in rows if name == method])

    return scores[:, 0].mean(), scores[:, 1].mean()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=["deep1",
                 "baseline", "deep2_wide8", "deep2_wide16", "deep2_wide32", "deep2_wide32_stride1", "deep2_wide32_hybrid", "deep2_wide64",
                 "deep3", "deep3_wide8", "deep3_wide16", "deep3_wide64", "deep3_wide32", "deep3_wide32_stride1", "deep3_wide32_hybrid",
                 "unet_deep2_wide32", "unet_deep3_wide32", "unet_deep3_wide32_s212", "unet_deep3_wide32_hybrid",
                 "deep2_wide32_s12", "deep3_wide32_s212", "deep3_wide32_s122",
                 "deep4", "deep5"],
        default="baseline"
    )
    parser.add_argument(
        "--method",
        choices=["baseline", "N2V", "N2VM", "N2VS", "N2VD", "N2VMD", "N2VAD"],
        default="baseline"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("baseline_results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adaptive-lr", action="store_true")
    parser.add_argument("--mask-start", type=float, default=0.02)
    parser.add_argument("--mask-warmup", type=int, default=100)
    parser.add_argument("--orientation-window", type=int, default=3)
    parser.add_argument("--replacement-window", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.mask_start <= 0.02:
        parser.error("mask-start must be between 0 and 0.02")
    if args.mask_warmup < 2:
        parser.error("mask-warmup must be at least 2")

    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")

    training_method = args.method

    torch.manual_seed(12)
    torch.set_num_threads(args.threads)
    print(f"Requested threads: {args.threads}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    dataset = Patches()
    if not dataset.files:
        parser.error("extract the student archive before running")
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # Select the architecture
    if args.architecture == "deep1":
        model = make_model_deep_1()
    elif args.architecture == "baseline":
        model = make_model_baseline() # this is equivalent ot deep_2
    elif args.architecture == "deep2_wide8":
        model = make_model_deep2_wide8()
    elif args.architecture == "deep2_wide16":
        model = make_model_deep2_wide16()
    elif args.architecture == "deep2_wide32":
        model = make_model_deep2_wide32()
    elif args.architecture == "deep2_wide32_stride1":
        model = make_model_deep2_wide32_stride1()
    elif args.architecture == "deep2_wide32_hybrid":
        model = make_model_deep2_wide32_hybrid()
    elif args.architecture == "deep2_wide64":
        model = make_model_deep2_wide64()
    elif args.architecture == "unet_deep2_wide32":
        model = UNetDeep2Wide32()
    elif args.architecture == "unet_deep3_wide32":
        model = UNetDeep3Wide32()
    elif args.architecture == "unet_deep3_wide32_s212":
        model = UNetDeep3Wide32S212()
    elif args.architecture == "unet_deep3_wide32_hybrid":
        model = UNetDeep3Wide32Hybrid()
    elif args.architecture == "deep3":
        model = make_model_deep_3()
    elif args.architecture == "deep3_wide8":
        model = make_model_deep3_wide8()
    elif args.architecture == "deep3_wide16":
        model = make_model_deep3_wide16()
    elif args.architecture == "deep3_wide64":
        model = make_model_deep3_wide64()
    elif args.architecture == "deep3_wide32":
        model = make_model_deep3_wide32()
    elif args.architecture == "deep3_wide32_hybrid":
        model = make_model_deep3_wide32_hybrid()
    elif args.architecture == "deep3_wide32_stride1":
        model = make_model_deep3_wide32_stride1()
    elif args.architecture == "deep2_wide32_s12":
        model = make_model_deep2_wide32_s12()
    elif args.architecture == "deep3_wide32_s212":
        model = make_model_deep3_wide32_s212()
    elif args.architecture == "deep3_wide32_s122":
        model = make_model_deep3_wide32_s122()
    elif args.architecture == "deep4":
        model = make_model_deep_4()
    elif args.architecture == "deep5":
        model = make_model_deep_5()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_psnr = float("-inf")
    best_epoch = 0
    scheduler = None

    if args.adaptive_lr:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=30,
            threshold=0.01,
            threshold_mode="abs",
            min_lr=1e-6
        )
    output = args.output
    output.mkdir(parents=True)
    with (output / "training.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "training_mse",
                      "validation_psnr", "validation_ssim",
                      "learning_rate", "mask_fraction"])
        #log.writerow(["epoch", "training_mse"])
        best_psnr = float("-inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            progress = min((epoch - 1) / (args.mask_warmup - 1), 1.0)
            mask_fraction = (args.mask_start + (0.02 - args.mask_start) * progress)

            for noisy in loader:
                optimizer.zero_grad()
                if training_method == "baseline":
                    prediction = model(noisy)
                    loss = (prediction - noisy).square().mean()
                elif training_method in ["N2V", "N2VM", "N2VS"]:
                    masked, mask = mask_pixels(noisy, fraction=mask_fraction)
                    prediction = model(masked)
                    loss = masked_mse(prediction, noisy, mask)
                elif training_method in ["N2VD", "N2VMD"]:
                    masked, mask = mask_pixels_directional(
                        noisy,
                        orientation_window=args.orientation_window,
                        replacement_window=args.replacement_window
                    )
                    prediction = model(masked)
                    loss = masked_mse(prediction, noisy, mask)
                elif training_method == "N2VAD":
                    masked, mask = mask_pixels_adaptive(noisy)
                    prediction = model(masked)
                    loss = masked_mse(prediction, noisy, mask)
                #loss = (model(noisy) - noisy).square().mean()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(noisy)
            print(f"Epoch {epoch}: training MSE {total / len(dataset):.6f}", flush=True)
            #log.writerow([epoch, total / len(dataset)])

            # validate after each epoch
            val_psnr, val_ssim = validate(model, args.method)

            current_lr = optimizer.param_groups[0]["lr"]

            log.writerow([epoch, total / len(dataset),
                          val_psnr, val_ssim, current_lr,
                          mask_fraction if training_method in
                                           ["N2V", "N2VM", "N2VS", "N2VD", "N2VMD"]
                          else ""])
            stream.flush()

            # Save best checkpoint based on raw validation PSNR
            if val_psnr > best_psnr:
                best_psnr = val_psnr

                torch.save(
                    model.state_dict(),
                    output / "best_weights.pt"
                )

                print(
                    f"New best checkpoint: epoch {epoch}, "
                    f"PSNR = {val_psnr:.4f} dB, "
                    f"SSIM = {val_ssim:.4f}",
                    flush=True
                )

            # Adaptive learning rate
            if scheduler is not None:
                scheduler.step(val_psnr)

    torch.save(model.state_dict(), output / "baseline_weights.pt")

    model.eval()
    rows = []
    noisy_files = sorted((ROOT / "val/full/noisy").glob("*/*/*.png"))
    for path in noisy_files:
        relative = path.relative_to(ROOT / "val/full/noisy")
        reference_path = ROOT / "val/full/reference" / relative
        noisy, reference = read_view(path), read_view(reference_path)
        prediction = predict_tiles(model, noisy, args.method)
        for name, image in (("noisy", noisy), (args.method, prediction)):
            rows.append((relative.as_posix(), name,
                         peak_signal_noise_ratio(reference, image, data_range=1.0),
                         structural_similarity(reference, image, data_range=1.0)))
        target = output / "predictions" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(np.clip(prediction, 0, 1) * 255).astype(np.uint8)).save(target)
    with (output / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["view", "method", "psnr", "ssim"])
        writer.writerows(rows)
    for name in ("noisy",  args.method):
        scores = np.array([(psnr, ssim) for _, method, psnr, ssim in rows if method == name])
        print(f"{name}: PSNR {scores[:, 0].mean():.2f} +/- {scores[:, 0].std():.2f}, "
              f"SSIM {scores[:, 1].mean():.4f} +/- {scores[:, 1].std():.4f}")
    print(f"Saved weights, loss, predictions and scores in {output}")


if __name__ == "__main__":
    main()
