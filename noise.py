"""
noise.py - Noise and Distribution Shift Module

Creates corrupted versions of test images to simulate distribution shift:
1. Gaussian Noise   - Adds random N(0, σ²) noise to pixel values
2. Gaussian Blur    - Applies Gaussian blur to simulate out-of-focus
3. Brightness Shift - Randomly scales pixel intensity

These perturbations test how well calibration methods handle
out-of-distribution / shifted inputs.
"""

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import config


def add_gaussian_noise(images, std=config.GAUSSIAN_NOISE_STD):
    """
    Add Gaussian noise to a batch of images.

    Args:
        images: torch.Tensor of shape (N, C, H, W), normalized
        std: standard deviation of the noise

    Returns:
        noisy_images: torch.Tensor with added noise
    """
    noise = torch.randn_like(images) * std
    noisy = images + noise
    return noisy


def add_gaussian_blur(images, kernel_size=config.GAUSSIAN_BLUR_KERNEL,
                       sigma=config.GAUSSIAN_BLUR_SIGMA):
    """
    Apply Gaussian blur to a batch of images.

    Creates a 2D Gaussian kernel and convolves it with each image channel.

    Args:
        images: torch.Tensor of shape (N, C, H, W)
        kernel_size: size of the Gaussian kernel (must be odd)
        sigma: standard deviation of the Gaussian

    Returns:
        blurred_images: torch.Tensor with Gaussian blur applied
    """
    # Create 1D Gaussian kernel
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()

    # Create 2D kernel via outer product
    gauss_2d = gauss_1d.unsqueeze(1) * gauss_1d.unsqueeze(0)
    gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)

    # Apply to each channel
    channels = images.shape[1]
    gauss_2d = gauss_2d.repeat(channels, 1, 1, 1)  # (C, 1, K, K)
    padding = kernel_size // 2

    blurred = F.conv2d(images, gauss_2d.to(images.device), padding=padding, groups=channels)
    return blurred


def adjust_brightness(images, factor_range=config.BRIGHTNESS_FACTOR_RANGE):
    """
    Randomly adjust brightness of a batch of images.

    Multiplies pixel values by a random factor sampled uniformly from the range.

    Args:
        images: torch.Tensor of shape (N, C, H, W)
        factor_range: tuple (min_factor, max_factor)

    Returns:
        adjusted_images: torch.Tensor with brightness modified
    """
    batch_size = images.shape[0]
    # Sample a random brightness factor for each image
    factors = torch.FloatTensor(batch_size, 1, 1, 1).uniform_(*factor_range)
    adjusted = images * factors.to(images.device)
    return adjusted


def apply_all_noise(images):
    """
    Apply all three noise types to a batch of images.

    This creates a combined corruption that simulates multiple
    real-world distribution shift scenarios simultaneously.

    Args:
        images: torch.Tensor of shape (N, C, H, W)

    Returns:
        corrupted: torch.Tensor with all noise types applied
    """
    corrupted = add_gaussian_noise(images)
    corrupted = add_gaussian_blur(corrupted)
    corrupted = adjust_brightness(corrupted)
    return corrupted


def create_noisy_loader(test_loader, noise_type="all"):
    """
    Create a new DataLoader with noisy versions of the test images.

    Args:
        test_loader: Original test DataLoader
        noise_type: "gaussian", "blur", "brightness", or "all"

    Returns:
        noisy_loader: DataLoader with corrupted images
    """
    print(f"\n  Creating noisy test data (type: {noise_type})...")

    all_images = []
    all_labels = []

    # Collect all test data and apply noise
    for images, labels in test_loader:
        if noise_type == "gaussian":
            noisy = add_gaussian_noise(images)
        elif noise_type == "blur":
            noisy = add_gaussian_blur(images)
        elif noise_type == "brightness":
            noisy = adjust_brightness(images)
        elif noise_type == "all":
            noisy = apply_all_noise(images)
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")

        all_images.append(noisy)
        all_labels.append(labels)

    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    print(f"  Noisy dataset size: {len(all_images)}")

    # Create new DataLoader
    noisy_dataset = TensorDataset(all_images, all_labels)
    noisy_loader = DataLoader(noisy_dataset, batch_size=config.BATCH_SIZE,
                               shuffle=False, num_workers=0)

    return noisy_loader


if __name__ == "__main__":
    # Quick visual test
    from dataset import generate_dataset
    _, _, test_loader, _ = generate_dataset()

    noisy_loader = create_noisy_loader(test_loader, noise_type="all")
    images, labels = next(iter(noisy_loader))
    print(f"Noisy batch shape: {images.shape}")
    print(f"Value range: [{images.min():.3f}, {images.max():.3f}]")
