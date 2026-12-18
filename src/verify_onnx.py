
import argparse
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

from onnx.export_onnx import make_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    # Load a 128 x 128 validation tile
    with Image.open(args.image) as image:
        noisy = np.asarray(image.convert("L"), dtype=np.float32) / 255.0

    tile = noisy[:128, :128][None, None].copy()

    # PyTorch inference
    model = make_model()
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.eval()

    with torch.no_grad():
        pytorch_output = model(torch.from_numpy(tile)).numpy()

    # ONNX inference
    session = ort.InferenceSession(
        args.onnx,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    onnx_output = session.run(None, {input_name: tile})[0]

    # Numerical comparison
    difference = np.abs(pytorch_output - onnx_output)

    print(f"Maximum absolute difference: {difference.max():.8g}")
    print(f"Mean absolute difference:    {difference.mean():.8g}")

    if np.allclose(pytorch_output, onnx_output, atol=1e-5, rtol=1e-5):
        print("PASS: ONNX and PyTorch predictions agree.")
    else:
        raise RuntimeError("FAIL: predictions do not agree.")


if __name__ == "__main__":
    main()
