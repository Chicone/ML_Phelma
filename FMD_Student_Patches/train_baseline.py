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

from noise2void import mask_pixels, masked_mse, predict_noise2void

ROOT = Path(__file__).resolve().parent


class Patches(Dataset):
    def __init__(self):
        self.files = sorted((ROOT / "train/patches/noisy").glob("*/*/*.png"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return torch.from_numpy(np.array(image, dtype=np.float32)[None] / 255)


def make_model_baseline():
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(4, 8, 3, 2, 1), nn.ReLU(),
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
                if method in ["baseline", "N2V"]:
                    result[y:y+128, x:x+128] = model(tile)[0, 0].numpy()
                elif method == "N2VM":
                    result[y:y+128, x:x+128] = predict_noise2void(model, tile)[0, 0].numpy()
                #result[y:y+128, x:x+128] = model(tile)[0, 0].numpy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=["baseline", "N2V", "N2VM"], default="baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("baseline_results"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")

    training_method = args.method

    torch.manual_seed(12)
    torch.set_num_threads(4)
    dataset = Patches()
    if not dataset.files:
        parser.error("extract the student archive before running")
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    model = make_model_baseline()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output = args.output
    output.mkdir(parents=True)
    with (output / "training.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "training_mse"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for noisy in loader:
                optimizer.zero_grad()
                if training_method == "baseline":
                    prediction = model(noisy)
                    loss = (prediction - noisy).square().mean()
                elif training_method in ["N2V", "N2VM"]:
                    masked, mask = mask_pixels(noisy)
                    prediction = model(masked)
                    loss = masked_mse(prediction, noisy, mask)
                #loss = (model(noisy) - noisy).square().mean()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(noisy)
            print(f"Epoch {epoch}: training MSE {total / len(dataset):.6f}", flush=True)
            log.writerow([epoch, total / len(dataset)])
            stream.flush()
    torch.save(model.state_dict(), output / "baseline_weights.pt")

    model.eval()
    rows = []
    noisy_files = sorted((ROOT / "val/full/noisy").glob("*/*/*.png"))
    for path in noisy_files:
        relative = path.relative_to(ROOT / "val/full/noisy")
        reference_path = ROOT / "val/full/reference" / relative
        noisy, reference = read_view(path), read_view(reference_path)
        prediction = predict_tiles(model, noisy, args.method)
        for name, image in (("noisy", noisy), ("baseline", prediction)):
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
    for name in ("noisy", "baseline"):
        scores = np.array([(psnr, ssim) for _, method, psnr, ssim in rows if method == name])
        print(f"{name}: PSNR {scores[:, 0].mean():.2f} +/- {scores[:, 0].std():.2f}, "
              f"SSIM {scores[:, 1].mean():.4f} +/- {scores[:, 1].std():.4f}")
    print(f"Saved weights, loss, predictions and scores in {output}")


if __name__ == "__main__":
    main()
