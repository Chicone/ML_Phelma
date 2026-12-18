
"""Export the trained N2VD denoising model to ONNX."""

import argparse
from pathlib import Path

import torch
from torch import nn


def make_model():
    """3-layer encoder-decoder, 32 initial channels, strides 2-1-2."""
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
        nn.Sigmoid(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Export trained denoising model to ONNX."
    )

    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained PyTorch weights (.pt)"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("denoising_model.onnx"),
        help="Output ONNX file"
    )

    args = parser.parse_args()

    # Reconstruct the architecture
    model = make_model()

    # Load trained weights
    state_dict = torch.load(
        args.weights,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Example input: batch=1, channels=1, 128x128
    dummy_input = torch.zeros(1, 1, 128, 128)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(args.output),
        input_names=["noisy_image"],
        output_names=["denoised_image"],
        opset_version=17,
        dynamo=False
    )

    print(f"ONNX model saved to: {args.output}")


if __name__ == "__main__":
    main()
