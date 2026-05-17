from __future__ import annotations

from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from med3d.data.io import load_medical_image
from med3d.data.preprocess import preprocess_volume
from med3d.data.augment import random_flip_3d, intensity_jitter, gaussian_noise, elastic_deformation


def list_nifti_files(folder: str | Path):
    folder = Path(folder)
    return sorted([p for p in folder.glob("*.nii*")])


def center_or_random_crop(image: np.ndarray, mask: np.ndarray | None, patch_size, foreground_prob=0.5):
    d, h, w = image.shape
    pd, ph, pw = patch_size
    pad = [(max(0, pd - d),), (max(0, ph - h),), (max(0, pw - w),)]
    pad_width = [(x[0] // 2, x[0] - x[0] // 2) for x in pad]
    if any(a + b > 0 for a, b in pad_width):
        image = np.pad(image, pad_width, mode="constant")
        if mask is not None:
            mask = np.pad(mask, pad_width, mode="constant")
        d, h, w = image.shape

    if mask is not None and mask.sum() > 0 and random.random() < foreground_prob:
        pts = np.argwhere(mask > 0)
        cz, cy, cx = pts[random.randrange(len(pts))]
    else:
        cz, cy, cx = random.randrange(d), random.randrange(h), random.randrange(w)

    z0 = int(np.clip(cz - pd // 2, 0, d - pd))
    y0 = int(np.clip(cy - ph // 2, 0, h - ph))
    x0 = int(np.clip(cx - pw // 2, 0, w - pw))
    img_patch = image[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
    mask_patch = None if mask is None else mask[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
    return img_patch, mask_patch


class MedicalVolumeDataset(Dataset):
    def __init__(self, images_dir, labels_dir=None, cfg=None, training=True):
        self.image_paths = list_nifti_files(images_dir)
        self.labels_dir = Path(labels_dir) if labels_dir else None
        self.cfg = cfg or {}
        self.training = training
        self.patch_size = self.cfg.get("data", {}).get("patch_size", [96, 96, 96])
        self.samples_per_volume = self.cfg.get("data", {}).get("samples_per_volume", 1) if training else 1
        if not self.image_paths:
            raise ValueError(f"No NIfTI files found in {images_dir}")

    def __len__(self):
        return len(self.image_paths) * self.samples_per_volume

    def __getitem__(self, idx):
        image_path = self.image_paths[idx // self.samples_per_volume]
        image, meta = load_medical_image(image_path)
        image, _ = preprocess_volume(image, meta, self.cfg, is_label=False)

        mask = None
        if self.labels_dir:
            mask_path = self.labels_dir / image_path.name
            mask, mask_meta = load_medical_image(mask_path)
            mask, _ = preprocess_volume(mask, mask_meta, self.cfg, is_label=True)
            mask = mask.astype(np.int64)

        if self.training and mask is not None:
            image, mask = center_or_random_crop(
                image, mask, self.patch_size,
                self.cfg.get("data", {}).get("foreground_oversample_prob", 0.5),
            )
            aug = self.cfg.get("augmentation", {})
            if aug.get("random_flip", True):
                image, mask = random_flip_3d(image, mask)
            if aug.get("intensity_jitter", True):
                image = intensity_jitter(image)
            if aug.get("gaussian_noise", True):
                image = gaussian_noise(image)
            if aug.get("elastic_deformation", False):
                image, mask = elastic_deformation(image, mask)

        image_t = torch.from_numpy(image[None].astype(np.float32))
        out = {"image": image_t, "path": str(image_path)}
        if mask is not None:
            out["mask"] = torch.from_numpy(mask.astype(np.int64))
        return out
