
"""Denoise an 8-bit grayscale image using an ONNX model."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

TILE_SIZE = 128


def denoise_image(session, image):
    height, width = image.shape

    # Pad to a multiple of 128 pixels.
    pad_h = (-height) % TILE_SIZE
    pad_w = (-width) % TILE_SIZE

    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w)),
        mode="reflect" if min(image.shape) > 1 else "edge",
    )

    result = np.empty_like(padded)

    input_name = session.get_inputs()[0].name

    # Process non-overlapping tiles, as during validation.
    for y in range(0, padded.shape[0], TILE_SIZE):
        for x in range(0, padded.shape[1], TILE_SIZE):

            tile = padded[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ][None, None].astype(np.float32)

            prediction = session.run(
                None, {input_name: tile}
            )[0]

            result[
                y:y + TILE_SIZE,
                x:x + TILE_SIZE
            ] = prediction[0, 0]

    return result[:height, :width]


def main():
    parser = argparse.ArgumentParser(
        description="Denoise a grayscale image with ONNX."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("denoising_model.onnx"),
    )
    args = parser.parse_args()

    with Image.open(args.input) as img:
        if img.mode != "L":
            parser.error(
                "Input must be an 8-bit grayscale image (mode L)."
            )
        noisy = np.asarray(img, dtype=np.float32) / 255.0

    session = ort.InferenceSession(
        str(args.model),
        providers=["CPUExecutionProvider"],
    )

    denoised = denoise_image(session, noisy)

    # Convert normalized predictions to 8-bit PNG.
    output = np.round(
        np.clip(denoised, 0, 1) * 255
    ).astype(np.uint8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output, mode="L").save(args.output)

    print(f"Saved denoised image: {args.output}")


if __name__ == "__main__":
    main()
