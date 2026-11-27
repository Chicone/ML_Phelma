"""Noise2Self denoising with a U-Net on the FMD student patches.

Self-supervised training (Batson & Royer, "Noise2Self: Blind Denoising by
Self-Supervision", ICML 2019). The masking is done by the `Masker` class of the
official implementation (https://github.com/czbiohub/noise2self, MIT licence),
imported from ../noise2self-master/mask.py:

1. A regular grid of pixels (one pixel every `grid` pixels in x and y) is hidden.
2. Each hidden pixel is replaced by the weighted mean of its 8 neighbours
   (Masker mode 'interpolate'), so the network never sees its original value.
3. The U-Net predicts the image and the loss (MSE) is computed ONLY on the hidden
   pixels, against their original noisy values.

The noise is independent from one pixel to the next, so it cannot be predicted
from the neighbours: the best the network can do is predict the underlying clean
signal. No clean reference is used for training.

Outputs (same format as train_baseline.py, so both methods can be compared):
    <output>/training.csv        epoch, masked training loss, validation PSNR
    <output>/learning_curve.png  learning curve (if matplotlib works)
    <output>/noise2self_weights.pt
    <output>/config.json         training settings (for the report)
    <output>/validation.csv      view, method, psnr, ssim
    <output>/predictions/...     denoised 512 x 512 validation views

Examples:
    python train_noise2self.py                                  # default training
    python train_noise2self.py --epochs 5 --base 16 --output quick_test
    python train_noise2self.py --weights n2s_results/noise2self_weights.pt --output eval_only
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
TILE = 128  # validation views are processed as 16 non-overlapping 128 x 128 tiles

# Official Noise2Self implementation, expected beside the FMD_Student_Patches folder.
N2S_REPO = ROOT.parent / "noise2self-master"
sys.path.append(str(N2S_REPO))
try:
    from mask import Masker
except ImportError:
    raise SystemExit(f"Cannot import Masker: put the noise2self repository in {N2S_REPO}")


# --------------------------------------------------------------------------- data

class Patches(Dataset):
    """The 1,120 noisy training patches, scaled to [0, 1], with optional augmentation."""

    def __init__(self, crop=None, augment=True):
        self.files = sorted((ROOT / "train/patches/noisy").glob("*/*/*.png"))
        self.crop = crop
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            x = torch.from_numpy(np.array(image, dtype=np.float32)[None] / 255)
        if self.crop and self.crop < x.shape[-1]:
            top, left = torch.randint(x.shape[-1] - self.crop + 1, (2,)).tolist()
            x = x[:, top:top + self.crop, left:left + self.crop]
        if self.augment:  # the 8 rotations / flips do not change the noise statistics
            x = torch.rot90(x, int(torch.randint(4, ())), dims=(1, 2))
            if torch.rand(()) < 0.5:
                x = x.flip(2)
        return x.contiguous()


def read_view(path):
    with Image.open(path) as image:
        return np.array(image, dtype=np.float32) / 255


# -------------------------------------------------------------------------- model

class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1, inplace=True),
        )


class UNet(nn.Module):
    """Standard U-Net: `depth` down-sampling steps, skip connections, 1 -> 1 channel.

    Input height and width must be divisible by 2**depth (128 / 8 = 16 for depth 3).
    No residual connection to the input: with the full (unmasked) image at inference
    time, it would copy the noisy pixel straight to the output.
    """

    def __init__(self, base=32, depth=3):
        super().__init__()
        channels = [base * 2 ** i for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        cin = 1
        for c in channels[:-1]:
            self.encoders.append(DoubleConv(cin, c))
            cin = c
        self.bottleneck = DoubleConv(channels[-2], channels[-1])
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.upsamples.append(nn.ConvTranspose2d(2 * c, c, 2, stride=2))
            self.decoders.append(DoubleConv(2 * c, c))
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for upsample, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = decoder(torch.cat((upsample(x), skip), dim=1))
        return self.head(x)


# ----------------------------------------------------------- Noise2Self (Masker)

def noise2self_loss(model, noisy, masker):
    """MSE between prediction and noisy input, computed on hidden pixels only.

    A random mask phase (one of grid**2) is drawn for each batch; Masker applies
    the same pixel grid to every image of the batch.
    """
    phase = int(torch.randint(len(masker), ()))
    net_input, mask = masker.mask(noisy, phase)   # mask: (H, W), 1 on hidden pixels
    prediction = model(net_input)
    hidden = mask.sum() * noisy.shape[0] * noisy.shape[1]
    return ((prediction - noisy) ** 2 * mask).sum() / hidden


# ---------------------------------------------------------------------- inference

def to_tiles(image):
    """512 x 512 view -> (16, 1, 128, 128) tensor of tiles, with their (x, y) corners."""
    corners = [(x, y) for y in range(0, image.shape[0], TILE) for x in range(0, image.shape[1], TILE)]
    tiles = np.stack([image[y:y + TILE, x:x + TILE] for x, y in corners])[:, None]
    return torch.from_numpy(np.ascontiguousarray(tiles)), corners


@torch.no_grad()
def denoise_view(model, image, masker, masked, device):
    """Denoise the 16 tiles of a view in one batch and put them back at their (x, y).

    masked=True  : Masker.infer_full_image, J-invariant prediction. The tiles are
                   passed grid**2 times, each time with a different pixel grid hidden;
                   every pixel is filled with the prediction made while it was hidden
                   (as asked in the brief).
    masked=False : the noisy tiles are passed once (faster, often sharper).
    """
    tiles, corners = to_tiles(image)
    tiles = tiles.to(device)
    if masked:
        prediction = masker.infer_full_image(tiles, model)
    else:
        prediction = model(tiles)
    prediction = prediction.cpu().numpy()[:, 0]
    result = np.empty_like(image)
    for tile, (x, y) in zip(prediction, corners):
        result[y:y + TILE, x:x + TILE] = tile
    return result


def validation_views():
    for path in sorted((ROOT / "val/full/noisy").glob("*/*/*.png")):
        relative = path.relative_to(ROOT / "val/full/noisy")
        yield relative, read_view(path), read_view(ROOT / "val/full/reference" / relative)


def quick_validation_psnr(model, masker, device):
    """Mean PSNR on the 15 views with fast (unmasked) inference, to monitor training."""
    model.eval()
    scores = [peak_signal_noise_ratio(reference, np.clip(denoise_view(model, noisy, masker, False, device), 0, 1),
                                      data_range=1.0)
              for _, noisy, reference in validation_views()]
    return float(np.mean(scores))


# ----------------------------------------------------------------------- training

def train(model, masker, args, device, output):
    dataset = Patches(crop=args.crop, augment=True)
    if not dataset.files:
        raise SystemExit("No training patches found: keep this script beside the train/ folder.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    with (output / "training.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_masked_mse", "val_psnr_unmasked", "lr", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            model.train()
            total, count = 0.0, 0
            for noisy in loader:
                noisy = noisy.to(device)
                loss = noise2self_loss(model, noisy, masker)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(noisy)
                count += len(noisy)
            lr = scheduler.get_last_lr()[0]
            scheduler.step()
            val_psnr = quick_validation_psnr(model, masker, device)
            seconds = time.time() - start
            history.append((epoch, total / count, val_psnr))
            print(f"Epoch {epoch:3d}/{args.epochs}: masked MSE {total / count:.6f}, "
                  f"val PSNR {val_psnr:.2f} dB, lr {lr:.2e}, {seconds:.0f}s", flush=True)
            log.writerow([epoch, total / count, val_psnr, lr, seconds])
            stream.flush()
    torch.save(model.state_dict(), output / "noise2self_weights.pt")
    return history


def plot_learning_curve(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    epochs, losses, psnrs = zip(*history)
    fig, left = plt.subplots(figsize=(6, 3.5))
    left.plot(epochs, losses, "o-", color="tab:blue")
    left.set_xlabel("Epoch")
    left.set_ylabel("Masked training MSE", color="tab:blue")
    right = left.twinx()
    right.plot(epochs, psnrs, "s--", color="tab:orange")
    right.set_ylabel("Validation PSNR (dB)", color="tab:orange")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- evaluation

def evaluate(model, masker, args, device, output):
    model.eval()
    rows = []
    for relative, noisy, reference in validation_views():
        prediction = np.clip(denoise_view(model, noisy, masker, args.inference == "masked", device), 0, 1)
        for name, image in (("noisy", noisy), ("noise2self", prediction)):
            rows.append((relative.as_posix(), name,
                         peak_signal_noise_ratio(reference, image, data_range=1.0),
                         structural_similarity(reference, image, data_range=1.0)))
        target = output / "predictions" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(prediction * 255).astype(np.uint8)).save(target)
    with (output / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["view", "method", "psnr", "ssim"])
        writer.writerows(rows)
    for name in ("noisy", "noise2self"):
        scores = np.array([(psnr, ssim) for _, method, psnr, ssim in rows if method == name])
        print(f"{name}: PSNR {scores[:, 0].mean():.2f} +/- {scores[:, 0].std():.2f}, "
              f"SSIM {scores[:, 1].mean():.4f} +/- {scores[:, 1].std():.4f}")


# ---------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="initial Adam learning rate (cosine decay)")
    parser.add_argument("--crop", type=int, default=64,
                        help="random training crop size (multiple of 8; 128 = full patch, slower)")
    parser.add_argument("--base", type=int, default=32, help="channels of the first U-Net level")
    parser.add_argument("--depth", type=int, default=3, help="number of U-Net down-sampling steps")
    parser.add_argument("--grid", type=int, default=4,
                        help="Masker width: 1 pixel out of grid x grid is hidden per pass")
    parser.add_argument("--inference", choices=("masked", "full"), default="masked",
                        help="masked: fill each pixel with its prediction while hidden; full: one pass")
    parser.add_argument("--weights", type=Path, help="skip training and evaluate these weights")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("n2s_results"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"choose a new output directory: {args.output}")
    if args.crop % 2 ** args.depth or TILE % 2 ** args.depth:
        parser.error("--crop and 128 must be divisible by 2**depth")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    masker = Masker(width=args.grid, mode="interpolate", infer_single_pass=False)
    model = UNet(args.base, args.depth).to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))

    history = None
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=device))
    else:
        history = train(model, masker, args, device, args.output)
    evaluate(model, masker, args, device, args.output)
    print(f"Saved results in {args.output}")
    if history:  # last, so a broken matplotlib/numpy install cannot lose the results
        print("Plotting learning curve...", flush=True)
        plot_learning_curve(history, args.output / "learning_curve.png")


if __name__ == "__main__":
    main()
