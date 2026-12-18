"""Train a small autoencoder on the same eight FMD patches for a few updates."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn


def read_patch(path):
    with Image.open(path) as image:
        if image.mode != "L" or image.size != (128, 128):
            raise ValueError(f"Expected a 128 x 128 grayscale patch: {path}")
        return np.array(image, dtype=np.float32) / 255


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("first_batch.png"),
                        help="Save the noisy patch (left) and reconstruction (right).")
    parser.add_argument("--steps", type=int, default=1, help="Number of updates on the same batch.")
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be at least 1.")
    data = Path(__file__).resolve().parent
    paths = sorted((data / "train" / "patches" / "noisy").glob("*/*/*.png"))[:8]
    if len(paths) < 8:
        parser.error("Extract the student ZIP and keep this script beside the train/ folder.")
    if options.output.exists():
        parser.error(f"Choose a new output name: {options.output}")

    torch.manual_seed(12)
    torch.set_num_threads(2)
    batch = torch.from_numpy(np.stack([read_patch(path) for path in paths])).unsqueeze(1)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 4, kernel_size=4, stride=2, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(4, 1, kernel_size=4, stride=2, padding=1),
        nn.Sigmoid(),
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # The baseline uses the same noisy patch as input and target.
    with torch.no_grad():
        initial_loss = loss_fn(model(batch), batch)
    for _ in range(options.steps):
        prediction = model(batch)
        loss = loss_fn(prediction, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        reconstruction = model(batch)
        updated_loss = loss_fn(reconstruction, batch)
        preview = torch.cat((batch[0, 0], reconstruction[0, 0]), dim=1)
        preview_pixels = preview.mul(255).round().to(torch.uint8).numpy()
    Image.fromarray(preview_pixels).save(options.output)
    print(f"First patch: {paths[0].relative_to(data)}")
    print(f"Batch shape: {tuple(batch.shape)} (images, channels, height, width)")
    print(f"MSE before and after {options.steps} update(s): {initial_loss.item():.5f} -> {updated_loss.item():.5f}")
    print(f"Saved {options.output} (left: noisy patch, right: reconstruction).")


if __name__ == "__main__":
    main()
