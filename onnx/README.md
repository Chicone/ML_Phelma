# Fluorescence Microscopy Denoising — N2VD

This package provides a trained convolutional encoder–decoder for denoising fluorescence microscopy images, trained using directional Noise2Void (N2VD).

## Requirements

Python 3.10 or later.

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Prediction

Run:

```bash
python predict.py noisy.png denoised.png --model denoising_model.onnx
```

The script reads an 8-bit grayscale image and saves the denoised result as a PNG.

## Preprocessing and inference

- Input pixel intensities are normalised to [0, 1] by dividing by 255.
- Images are processed in non-overlapping 128 × 128 tiles.
- Images whose dimensions are not multiples of 128 are padded before inference and cropped back to their original dimensions.
- The model outputs normalised intensities, converted to 8-bit grayscale for saving.
- No masking is performed during inference.

## Model architecture

Convolutional encoder–decoder with three encoder layers, 32 initial channels, encoder strides 2–1–2 and no skip connections.

The network has 242,785 trainable parameters.

## Validation

The exported ONNX model was compared against the original PyTorch network on a validation image tile.

Maximum absolute prediction difference: 1.79 × 10⁻⁷.

The predictions agreed within numerical precision.