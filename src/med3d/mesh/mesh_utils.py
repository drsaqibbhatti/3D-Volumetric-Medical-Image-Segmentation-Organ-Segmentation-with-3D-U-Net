from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from skimage.measure import marching_cubes, mesh_surface_area
from scipy.spatial.transform import Rotation

from med3d.data.io import load_medical_image


def extract_mesh(mask: np.ndarray, spacing=(1.0, 1.0, 1.0), level: float = 0.5):
    binary = (mask > 0).astype(np.float32)
    if binary.sum() == 0:
        raise ValueError("Mask is empty. Cannot extract mesh.")
    verts, faces, normals, values = marching_cubes(binary, level=level, spacing=tuple(spacing))
    return verts, faces, normals, values


def save_obj(verts: np.ndarray, faces: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[2]:.6f} {v[1]:.6f} {v[0]:.6f}\n")
        for face in faces:
            a, b, c = face + 1
            f.write(f"f {a} {b} {c}\n")


def compute_measurements(mask: np.ndarray, verts: np.ndarray, faces: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> dict:
    binary = mask > 0
    voxel_volume = float(np.prod(spacing))
    volume = float(binary.sum() * voxel_volume)
    surface_area = float(mesh_surface_area(verts, faces))
    coords = np.argwhere(binary).astype(np.float64)
    coords_mm = coords * np.array(spacing, dtype=np.float64)
    centroid = coords_mm.mean(axis=0).tolist() if len(coords_mm) else [0.0, 0.0, 0.0]
    bbox_min = coords_mm.min(axis=0).tolist() if len(coords_mm) else [0.0, 0.0, 0.0]
    bbox_max = coords_mm.max(axis=0).tolist() if len(coords_mm) else [0.0, 0.0, 0.0]

    principal_axes = []
    eigenvalues = []
    if len(coords_mm) >= 3:
        centered = coords_mm - coords_mm.mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        eigenvalues = vals[order].tolist()
        principal_axes = vecs[:, order].T.tolist()

    return {
        "volume_mm3": volume,
        "surface_area_mm2": surface_area,
        "centroid_zyx_mm": centroid,
        "bbox_min_zyx_mm": bbox_min,
        "bbox_max_zyx_mm": bbox_max,
        "principal_axes_zyx": principal_axes,
        "principal_axis_variances": eigenvalues,
        "voxel_count": int(binary.sum()),
        "spacing_zyx_mm": list(map(float, spacing)),
    }


def mesh_and_measure_from_mask(mask_path: str | Path, mesh_output: str | Path, json_output: str | Path, level: float = 0.5):
    mask, meta = load_medical_image(mask_path)
    spacing = meta.get("spacing", (1.0, 1.0, 1.0))
    verts, faces, normals, values = extract_mesh(mask, spacing=spacing, level=level)
    save_obj(verts, faces, mesh_output)
    measurements = compute_measurements(mask, verts, faces, spacing=spacing)
    json_output = Path(json_output)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(measurements, f, indent=2)
    return measurements
