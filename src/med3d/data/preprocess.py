from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np
from scipy.ndimage import zoom


def intensity_window(volume: np.ndarray, window: Sequence[float]) -> np.ndarray:
    lo, hi = float(window[0]), float(window[1])
    volume = np.clip(volume, lo, hi)
    return volume


def normalize(volume: np.ndarray, method: str = "zscore") -> np.ndarray:
    volume = volume.astype(np.float32)
    if method == "zscore":
        mean = volume.mean()
        std = volume.std() + 1e-8
        return (volume - mean) / std
    if method == "minmax":
        mn, mx = volume.min(), volume.max()
        return (volume - mn) / (mx - mn + 1e-8)
    return volume


def resample_to_spacing(
    volume: np.ndarray,
    current_spacing: Sequence[float],
    target_spacing: Sequence[float],
    is_label: bool = False,
) -> np.ndarray:
    current = np.array(current_spacing, dtype=np.float32)
    target = np.array(target_spacing, dtype=np.float32)
    factors = current / target
    order = 0 if is_label else 1
    return zoom(volume, factors, order=order).astype(np.float32)


def preprocess_volume(volume: np.ndarray, meta: dict, cfg: dict, is_label: bool = False) -> Tuple[np.ndarray, dict]:
    spacing = meta.get("spacing", cfg["data"].get("target_spacing", [1, 1, 1]))
    target_spacing = cfg["data"].get("target_spacing", spacing)
    volume = resample_to_spacing(volume, spacing, target_spacing, is_label=is_label)
    if not is_label:
        volume = intensity_window(volume, cfg["data"].get("intensity_window", [-1000, 1000]))
        volume = normalize(volume, cfg["data"].get("normalize", "zscore"))
    new_meta = dict(meta)
    new_meta["spacing"] = target_spacing
    return volume, new_meta
