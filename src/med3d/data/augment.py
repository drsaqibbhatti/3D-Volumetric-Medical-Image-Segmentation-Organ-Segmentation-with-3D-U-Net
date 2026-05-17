from __future__ import annotations

import random
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def random_flip_3d(image: np.ndarray, mask: np.ndarray, p: float = 0.5):
    for axis in range(3):
        if random.random() < p:
            image = np.flip(image, axis=axis).copy()
            mask = np.flip(mask, axis=axis).copy()
    return image, mask


def intensity_jitter(image: np.ndarray, p: float = 0.5):
    if random.random() < p:
        scale = random.uniform(0.9, 1.1)
        shift = random.uniform(-0.1, 0.1)
        image = image * scale + shift
    return image


def gaussian_noise(image: np.ndarray, p: float = 0.3):
    if random.random() < p:
        image = image + np.random.normal(0, 0.03, size=image.shape).astype(np.float32)
    return image


def elastic_deformation(image: np.ndarray, mask: np.ndarray, alpha: float = 8.0, sigma: float = 4.0, p: float = 0.2):
    if random.random() >= p:
        return image, mask
    shape = image.shape
    dz = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    indices = (z + dz, y + dy, x + dx)
    image_warped = map_coordinates(image, indices, order=1, mode="reflect").astype(np.float32)
    mask_warped = map_coordinates(mask, indices, order=0, mode="nearest").astype(mask.dtype)
    return image_warped, mask_warped
