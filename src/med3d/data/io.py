from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np
import SimpleITK as sitk
import nibabel as nib


def load_medical_image(path: str | Path) -> Tuple[np.ndarray, dict]:
    path = Path(path)
    if path.is_dir():
        return load_dicom_series(path)
    if path.name.endswith(".nii") or path.name.endswith(".nii.gz"):
        return load_nifti(path)
    raise ValueError(f"Unsupported image path: {path}")


def load_dicom_series(folder: str | Path) -> Tuple[np.ndarray, dict]:
    folder = str(folder)
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(folder)
    if not series_ids:
        raise ValueError(f"No DICOM series found in {folder}")
    files = reader.GetGDCMSeriesFileNames(folder, series_ids[0])
    reader.SetFileNames(files)
    image = reader.Execute()
    arr = sitk.GetArrayFromImage(image).astype(np.float32)  # z,y,x
    meta = {
        "spacing": image.GetSpacing()[::-1],
        "origin": image.GetOrigin(),
        "direction": image.GetDirection(),
        "sitk_image": image,
    }
    return arr, meta


def load_nifti(path: str | Path) -> Tuple[np.ndarray, dict]:
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    # Convert x,y,z to z,y,x for PyTorch-style processing.
    arr = np.transpose(data, (2, 1, 0))
    spacing_xyz = img.header.get_zooms()[:3]
    meta = {
        "spacing": spacing_xyz[::-1],
        "affine": img.affine,
        "nib_image": img,
    }
    return arr, meta


def save_nifti_zyx(array: np.ndarray, path: str | Path, reference_meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data_xyz = np.transpose(array.astype(np.float32), (2, 1, 0))
    affine = np.eye(4)
    if reference_meta and "affine" in reference_meta:
        affine = reference_meta["affine"]
    nib.save(nib.Nifti1Image(data_xyz, affine), str(path))
