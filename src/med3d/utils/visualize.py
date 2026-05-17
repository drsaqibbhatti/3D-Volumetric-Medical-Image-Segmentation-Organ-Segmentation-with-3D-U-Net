from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def save_middle_slice_overlay(image: np.ndarray, mask: np.ndarray, output: str | Path) -> None:
    z = image.shape[0] // 2
    plt.figure(figsize=(6, 6))
    plt.imshow(image[z], cmap="gray")
    plt.imshow(np.ma.masked_where(mask[z] == 0, mask[z]), alpha=0.4)
    plt.axis("off")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, bbox_inches="tight", dpi=150)
    plt.close()
