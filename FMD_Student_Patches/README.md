Project: Intro ML and DL.
Dawood AL CHANI, Associate Professor, Phelma.



# FMD denoising

Start by opening a noisy image and its averaged reference from the validation
set. Find a feature you want to preserve.

## Run one training batch

From this extracted folder, run `python start_with_one_batch.py`.
The script uses Python with NumPy, Pillow and PyTorch. It loads eight training
patches, divides pixel values by 255 and uses the same noisy patches as inputs
and targets. It prints the loss before and after one update and saves
`first_batch.png` with the noisy patch on the left and its reconstruction
on the right. To see which structures the model learns to reproduce, run
`python start_with_one_batch.py --steps 400 --output after_400.png`. Both runs
train only on the same eight noisy patches. Compare the loss and both previews.

Loss after 1 and 400 updates

*MSE before and after 1 update(s): 0.24982 -> 0.24940*

*MSE before and after 400 update(s): 0.24982 -> 0.00199## Train and evaluate the baseline*

Run `python train_baseline.py` for three short CPU epochs. The script uses all
1,120 patches, saves the model and training loss, reconstructs the 15 validation
views from tiles, and writes per view PSNR and SSIM scores. The output folder
contains its predictions so you can compare them with the noisy inputs and
references. Choose a new output folder for another run with `--output`.
Scores use floating point values in [0, 1] with `data_range=1`, before PNG
rounding. The summary uses population standard deviation.

Read the code and adapt the training and prediction steps to your chosen
method. Report your training settings, a table of scores and matching crops.
A lower training loss describes how well the network reproduces the noisy
training images. Check validation images and metrics to assess denoising.

## Use the project data

- Train on the 1,120 noisy PNG patches in `train/patches/noisy/`.
  Train both models on the same patches. The crops favor locations with visible
  structure. Their pixel values still come directly from the noisy captures.

- Validate on 15 paired 512 × 512 views in `val/full/`.
  Use matching `pair_id` values in `manifest.csv`.

- For patch inference, use the 16 aligned tiles per view in `val/patches/`.
  Match noisy and reference tiles by `pair_id`, `x`, and `y`. Coordinates begin
  at the upper-left corner. Place predictions back at these coordinates and
  compute PSNR and SSIM per reconstructed image.

- Use the same intensity conversion for every image. PNGs contain the original
  8-bit values. Dividing by 255 gives a common [0, 1] scale.

- Validation references are averages of repeated captures. Use them to inspect
  and score outputs. The test images and references are held by the instructor.

Source: University of Notre Dame FMD release, https://doi.org/10.7274/r0-ed2r-4052.
The source dataset uses CC BY-SA 4.0. This bundle crops the original images
and assigns scenes to classroom partitions.

## Tutorials for your chosen method

The [Noise2Void project](https://github.com/juglab/n2v) provides the original
implementation and example notebooks. The
[ZeroCostDL4Mic project](https://github.com/HenriquesLab/ZeroCostDL4Mic)
provides microscopy notebooks for training and inspecting models. You may adapt
a published implementation and cite it. Explain how it uses the project data.

## Final submission

Submit a report of at most five pages, an A4 poster, and your trained model
exported to ONNX. Provide a prediction script that reads a noisy image and saves
the denoised output. Include the preprocessing, required packages and run
instructions. Check the exported model on a validation image before submission.
See the project presentation for the report contents and ONNX resources.
