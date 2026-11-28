import torch

def mask_pixels(noisy, fraction=0.02):

    # Create a mask with random pixels and extract them
    masked = noisy.clone()
    mask = torch.rand_like(noisy) < fraction # selects only a small fraction of the pixels
    indices = mask.nonzero() # selects the indices of the selected pixels

    for b, c, y, x in indices: # batch, channel, row, column

        # Select a random neighboring pixel
        while True:
            # Generate integers from -2 to 2 and convert to Python integer
            dy = torch.randint(-2, 3, (1,)).item()
            dx = torch.randint(-2, 3, (1,)).item()

            # Calculate coordinates of the neighbor  pixels
            ny = y + dy
            nx = x + dx

            # Check neighbor pixel is within the image and not the central pixel
            if (dy != 0 or dx != 0) and \
                    0 <= ny < noisy.shape[2] and \
                    0 <= nx < noisy.shape[3]:
                break

        # Here we replace the selected pixel with the intensity of the neighbor pixel
        masked[b, c, y, x] = noisy[b, c, ny, nx]

    return masked, mask

def masked_mse(prediction, noisy, mask):
    # This function calculates the loss from the masked pixels only
    error = (prediction - noisy).square() # square errors for each pixel
    loss = error[mask].mean() # loss is mse on masked pixels ONLY

    return loss

def predict_noise2void(model, noisy, fraction=0.02):

    result = torch.zeros_like(noisy)

