import torch
import torch.nn.functional as F

def mask_pixels(noisy, fraction=0.02, mask=None):
    # Create a mask with random pixels and extract them
    masked = noisy.clone()

    if mask is None:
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

def predict_noise2void(model, noisy, fraction=0.02,
                       structured=False, directional=False):

    model.eval()
    result = torch.zeros_like(noisy)
    height, width = noisy.shape[-2:]
    n_masks = round(1 / fraction)

    if structured:
        masks = generate_structured_masks(height, width)
    else:
        masks = generate_masks(height, width, n_masks)

    with torch.no_grad():
        for mask in masks:

            mask = mask.to(noisy.device)
            mask = mask.expand_as(noisy)

            # Select the replacement strategy
            if directional:
                masked, mask = mask_pixels_directional(
                    noisy, mask=mask
                )
            else:
                masked, mask = mask_pixels(
                    noisy, mask=mask
                )

            prediction = model(masked)
            result[mask] = prediction[mask]

    return result

def generate_masks(height, width, n_masks=50): # 50 masks becaise each masks uses 2% of pixels

    # Randomly shuffle all pixel indices
    indices = torch.randperm(height * width)

    # Divide indices into non-overlapping groups
    groups = torch.tensor_split(indices, n_masks)

    masks = []

    for group in groups:

        # Create an empty boolean mask
        mask = torch.zeros(height * width, dtype=torch.bool)

        # Select the pixels belonging to this group
        mask[group] = True

        # Restore the spatial dimensions
        mask = mask.reshape(height, width)

        masks.append(mask)

    return masks

def generate_structured_masks(height, width):

    masks = []

    for y in range(5):
        for x in range(10):

            # Create an empty boolean mask
            mask = torch.zeros(height, width, dtype=torch.bool)

            # Select regularly spaced pixels
            mask[y::5, x::10] = True

            masks.append(mask)

    return masks

def structure_tensor(image, orientation_window=3):

    # Calculate horizontal and vertical gradients
    Ix = (image[:, :, 1:-1, 2:] -
          image[:, :, 1:-1, :-2]) / 2

    Iy = (image[:, :, 2:, 1:-1] -
          image[:, :, :-2, 1:-1]) / 2

    r = orientation_window // 2

    Jxx = F.avg_pool2d(Ix ** 2, orientation_window, stride=1, padding=r)
    Jyy = F.avg_pool2d(Iy ** 2, orientation_window, stride=1, padding=r)
    Jxy = F.avg_pool2d(Ix * Iy, orientation_window, stride=1, padding=r)

    return Jxx, Jyy, Jxy

def structure_coherence(Jxx, Jyy, Jxy):

    # Difference between the two eigenvalues
    delta = torch.sqrt(
        (Jxx - Jyy)**2 + 4 * Jxy**2
    )

    # Sum of the two eigenvalues
    trace = Jxx + Jyy

    # Normalised coherence
    coherence = delta / (trace + 1e-8)

    return coherence.clamp(0, 1)

def fibre_orientation(image, orientation_window=3):

    Jxx, Jyy, Jxy = structure_tensor(image, orientation_window)

    theta = 0.5 * torch.atan2(2 * Jxy, Jxx - Jyy)

    return theta + torch.pi / 2

def fibre_orientation_coherence(image):

    Jxx, Jyy, Jxy = structure_tensor(image)

    # Local fibre orientation
    theta = 0.5 * torch.atan2(
        2 * Jxy, Jxx - Jyy
    ) + torch.pi / 2

    # Confidence in the local orientation
    coherence = structure_coherence(Jxx, Jyy, Jxy)

    return theta, coherence

def directional_offsets(theta):

    candidates = []

    for dy in range(-2, 3):
        for dx in range(-2, 3):

            if dx == 0 and dy == 0:
                continue

            # Direction towards the neighbouring pixel
            angle = torch.atan2(
                theta.new_tensor(dy),
                theta.new_tensor(dx)
            )

            # Alignment with the fibre direction
            score = torch.abs(torch.cos(angle - theta))

            candidates.append((dy, dx, score.item()))

    # Sort neighbours by directional alignment
    candidates.sort(key=lambda p: p[2], reverse=True)

    return candidates

def prepare_directional_image(noisy, mask):

    # Remove all masked pixel intensities
    visible = noisy.masked_fill(mask, 0)

    # Calculate local sum of visible intensities
    local_sum = F.avg_pool2d(
        visible, 3, stride=1, padding=1
    )

    # Calculate local fraction of visible pixels
    local_count = F.avg_pool2d(
        (~mask).float(), 3, stride=1, padding=1
    )

    # Estimate missing intensities
    local_mean = local_sum / local_count.clamp_min(1e-8)

    # Fill masked pixels with estimated intensities
    image = torch.where(mask, local_mean, noisy)

    return image

def mask_pixels_directional(
    noisy, fraction=0.02, mask=None,
    orientation_window=3,
    replacement_window=5
):
    masked = noisy.clone()

    if mask is None:
        mask = torch.rand_like(noisy) < fraction

    image = prepare_directional_image(noisy, mask)
    orientation = fibre_orientation(image, orientation_window)
    height, width = noisy.shape[-2:]

    # Extract all masked pixel coordinates
    b, c, y, x = mask.nonzero(as_tuple=True)

    if y.numel() == 0:
        return masked, mask

    # Obtain fibre orientations
    oy = (y - 1).clamp(0, height - 3)
    ox = (x - 1).clamp(0, width - 3)

    theta = orientation[b, c, oy, ox]

    r = replacement_window // 2

    offsets = torch.tensor(
        [(dy, dx)
         for dy in range(-r, r + 1)
         for dx in range(-r, r + 1)
         if dy != 0 or dx != 0],
        device=noisy.device
    )

    dy = offsets[:, 0]
    dx = offsets[:, 1]

    # Calculate candidate directions
    angles = torch.atan2(dy.float(), dx.float())

    # Calculate alignment for all pixels and candidates
    scores = torch.abs(
        torch.cos(angles[None, :] - theta[:, None])
    )

    # Calculate neighbour coordinates
    ny = y[:, None] + dy[None, :]
    nx = x[:, None] + dx[None, :]

    # Check image boundaries
    valid = (
        (ny >= 0) & (ny < height) &
        (nx >= 0) & (nx < width)
    )

    ny = ny.clamp(0, height - 1)
    nx = nx.clamp(0, width - 1)

    # Exclude masked neighbours
    valid &= ~mask[b[:, None], c[:, None], ny, nx]

    # Exclude invalid candidates from selection
    scores = scores.masked_fill(~valid, -1)

    # Select the best neighbour for every masked pixel
    best = scores.argmax(dim=1)
    rows = torch.arange(len(y), device=noisy.device)

    replacement = noisy[
        b, c, ny[rows, best], nx[rows, best]
    ]

    # Fall back to local mean if no neighbour is valid
    replacement = torch.where(
        valid.any(dim=1),
        replacement,
        image[b, c, y, x]
    )

    masked[b, c, y, x] = replacement

    return masked, mask

def mask_pixels_adaptive(noisy, fraction=0.02, mask=None):
    masked = noisy.clone()

    if mask is None:
        mask = torch.rand_like(noisy) < fraction

    image = prepare_directional_image(noisy, mask)
    orientation, coherence = fibre_orientation_coherence(image)
    height, width = noisy.shape[-2:]

    # Extract all masked pixel coordinates
    b, c, y, x = mask.nonzero(as_tuple=True)

    if y.numel() == 0:
        return masked, mask

    # Obtain fibre orientations
    oy = (y - 1).clamp(0, height - 3)
    ox = (x - 1).clamp(0, width - 3)

    theta = orientation[b, c, oy, ox]
    confidence = coherence[b, c, oy, ox]

    # Generate the 24 possible neighbour offsets
    offsets = torch.tensor(
        [(dy, dx)
         for dy in range(-2, 3)
         for dx in range(-2, 3)
         if dy != 0 or dx != 0],
        device=noisy.device
    )

    dy = offsets[:, 0]
    dx = offsets[:, 1]

    # Calculate candidate directions
    angles = torch.atan2(dy.float(), dx.float())

    # Calculate alignment for all pixels and candidates
    scores = torch.abs(
        torch.cos(angles[None, :] - theta[:, None])
    )

    # Calculate neighbour coordinates
    ny = y[:, None] + dy[None, :]
    nx = x[:, None] + dx[None, :]

    # Check image boundaries
    valid = (
        (ny >= 0) & (ny < height) &
        (nx >= 0) & (nx < width)
    )

    ny = ny.clamp(0, height - 1)
    nx = nx.clamp(0, width - 1)

    # Exclude masked neighbours
    valid &= ~mask[b[:, None], c[:, None], ny, nx]

    # Exclude invalid candidates from selection
    scores = scores.masked_fill(~valid, -1)

    # Best directionally aligned neighbour
    best_directional = scores.argmax(dim=1)

    # Random valid neighbour
    random_scores = torch.rand_like(scores)
    random_scores = random_scores.masked_fill(~valid, -1)
    best_random = random_scores.argmax(dim=1)

    # Decide whether to use directional replacement
    use_directional = confidence > 0.5
    #use_directional = torch.rand_like(confidence) < confidence

    # Select the replacement strategy
    best = torch.where(
        use_directional,
        best_directional,
        best_random
    )
    rows = torch.arange(len(y), device=noisy.device)

    replacement = noisy[
        b, c, ny[rows, best], nx[rows, best]
    ]

    # Fall back to local mean if no neighbour is valid
    replacement = torch.where(
        valid.any(dim=1),
        replacement,
        image[b, c, y, x]
    )

    masked[b, c, y, x] = replacement

    return masked, mask
