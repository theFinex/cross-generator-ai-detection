"""
Synthetic data generator for DCD paper experiments.
All random operations are seeded for full determinism.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

# Global seeds — set at import time for determinism
np.random.seed(42)
torch.manual_seed(42)


# ---------------------------------------------------------------------------
# Low-level image generators
# ---------------------------------------------------------------------------

def _make_real_image(rng: np.random.Generator, img_size: int) -> np.ndarray:
    """
    Physics-like image:
      1. White noise base
      2. 1/f^2 power-spectrum filter (natural image statistics)
      3. Local correlation via Gaussian smoothing (sigma=2.0)
      4. Poisson-like noise: var = 0.01*|mean| + 0.001
      5. Patch-level variance proportional to local mean (camera physics)
    Returns float32 array in [0, 1], shape (img_size, img_size).
    """
    # 1. White noise
    noise = rng.standard_normal((img_size, img_size)).astype(np.float32)

    # 2. 1/f^2 power-spectrum filter in Fourier domain
    fx = np.fft.fftfreq(img_size).astype(np.float32)
    fy = np.fft.fftfreq(img_size).astype(np.float32)
    FX, FY = np.meshgrid(fx, fy)
    freq_mag = np.sqrt(FX ** 2 + FY ** 2)
    freq_mag[0, 0] = 1.0  # avoid divide-by-zero at DC
    filt = (1.0 / (freq_mag ** 2)).astype(np.float32)
    filt[0, 0] = 0.0  # zero DC (remove mean)

    spectrum = np.fft.fft2(noise)
    filtered = np.real(np.fft.ifft2(spectrum * filt)).astype(np.float32)

    # 3. Local correlation — Gaussian sigma=2.0
    smoothed = gaussian_filter(filtered, sigma=2.0).astype(np.float32)

    # Normalise to [0,1] before noise injection
    lo, hi = smoothed.min(), smoothed.max()
    if hi > lo:
        smoothed = (smoothed - lo) / (hi - lo)
    else:
        smoothed = np.zeros_like(smoothed)

    # 4. Poisson-like noise
    signal_mean = float(np.abs(smoothed).mean())
    noise_var = 0.01 * signal_mean + 0.001
    poisson_noise = rng.normal(0.0, np.sqrt(noise_var), size=smoothed.shape).astype(np.float32)

    # 5. Patch-level variance proportional to local mean (camera physics)
    patch_size = img_size // 7  # ~32 px for 224-px images
    patch_weight = np.ones_like(smoothed)
    for i in range(0, img_size, patch_size):
        for j in range(0, img_size, patch_size):
            patch = smoothed[i:i + patch_size, j:j + patch_size]
            local_mean = float(np.abs(patch).mean())
            scale = 1.0 + 0.5 * local_mean  # variance scales with brightness
            patch_weight[i:i + patch_size, j:j + patch_size] = scale

    result = smoothed + poisson_noise * patch_weight

    # Final normalise to [0,1]
    lo, hi = result.min(), result.max()
    if hi > lo:
        result = (result - lo) / (hi - lo)
    else:
        result = np.zeros_like(result)
    return result.astype(np.float32)


def _make_fake_image(rng: np.random.Generator, img_size: int) -> np.ndarray:
    """
    Generator-like image:
      1. Uniform noise base (not Gaussian)
      2. Flat power spectrum (uniform frequency content)
      3. Global correlation via large Gaussian smoothing (sigma=8.0)
      4. Uniform Gaussian noise (not Poisson-like)
    Returns float32 array in [0, 1], shape (img_size, img_size).
    """
    # 1. Uniform noise
    noise = rng.uniform(0.0, 1.0, size=(img_size, img_size)).astype(np.float32)

    # 2. Flat power spectrum — keep all frequencies equally weighted
    spectrum = np.fft.fft2(noise)
    magnitude = np.abs(spectrum)
    magnitude = np.where(magnitude > 0, magnitude, 1.0)
    flat_spectrum = spectrum / magnitude  # unit magnitude everywhere
    flat_img = np.real(np.fft.ifft2(flat_spectrum)).astype(np.float32)

    # 3. Global correlation — large Gaussian sigma=8.0
    smoothed = gaussian_filter(flat_img, sigma=8.0).astype(np.float32)

    # Normalise
    lo, hi = smoothed.min(), smoothed.max()
    if hi > lo:
        smoothed = (smoothed - lo) / (hi - lo)
    else:
        smoothed = np.zeros_like(smoothed)

    # 4. Uniform Gaussian noise (constant variance — not signal-dependent)
    gauss_noise = rng.normal(0.0, 0.05, size=smoothed.shape).astype(np.float32)
    result = smoothed + gauss_noise

    lo, hi = result.min(), result.max()
    if hi > lo:
        result = (result - lo) / (hi - lo)
    else:
        result = np.zeros_like(result)
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_dataset(
    n_real: int,
    n_fake: int,
    img_size: int = 224,
    seed: int = 42,
) -> dict:
    """
    Generate a labelled dataset of synthetic images.

    Labels:
      1 = REAL (physics-like)
      0 = FAKE (generator-like)

    Returns
    -------
    dict with keys:
      "images" : FloatTensor  shape (N, 1, img_size, img_size), values in [0,1]
      "labels" : LongTensor   shape (N,), values in {0, 1}
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    real_imgs = [_make_real_image(rng, img_size) for _ in range(n_real)]
    fake_imgs = [_make_fake_image(rng, img_size) for _ in range(n_fake)]

    all_imgs = real_imgs + fake_imgs
    all_labels = [1] * n_real + [0] * n_fake

    images_np = np.stack(all_imgs, axis=0)[:, np.newaxis, :, :]  # (N,1,H,W)
    images_t = torch.from_numpy(images_np)
    labels_t = torch.tensor(all_labels, dtype=torch.long)

    # Shuffle jointly
    perm = torch.randperm(len(labels_t), generator=torch.Generator().manual_seed(seed))
    return {"images": images_t[perm], "labels": labels_t[perm]}


def generate_train_val_test(seed: int = 42) -> dict:
    """
    Generate canonical train / val / test splits.

    Split sizes
    -----------
    train : 1000 real + 1000 fake = 2000 samples
    val   :  200 real +  200 fake =  400 samples
    test  :  500 real +  500 fake = 1000 samples

    Returns
    -------
    dict with keys "train", "val", "test".
    Each value is a dict {"images": FloatTensor, "labels": LongTensor}.
    """
    # Use distinct sub-seeds so splits never overlap
    train = generate_dataset(n_real=1000, n_fake=1000, img_size=224, seed=seed)
    val   = generate_dataset(n_real=200,  n_fake=200,  img_size=224, seed=seed + 1)
    test  = generate_dataset(n_real=500,  n_fake=500,  img_size=224, seed=seed + 2)
    return {"train": train, "val": val, "test": test}


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    splits = generate_train_val_test()
    for name, split in splits.items():
        imgs, labels = split["images"], split["labels"]
        print(
            f"{name:5s}  images={tuple(imgs.shape)}  "
            f"real={int((labels==1).sum())}  fake={int((labels==0).sum())}  "
            f"min={imgs.min():.4f}  max={imgs.max():.4f}"
        )
