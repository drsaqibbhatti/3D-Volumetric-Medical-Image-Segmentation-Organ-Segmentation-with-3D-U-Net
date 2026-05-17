from __future__ import annotations

import numpy as np
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import binary_erosion


def dice_score(pred: np.ndarray, target: np.ndarray, label: int = 1, eps: float = 1e-8) -> float:
    p = pred == label
    t = target == label
    inter = np.logical_and(p, t).sum()
    denom = p.sum() + t.sum()
    return float((2 * inter + eps) / (denom + eps))


def iou_score(pred: np.ndarray, target: np.ndarray, label: int = 1, eps: float = 1e-8) -> float:
    p = pred == label
    t = target == label
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return float((inter + eps) / (union + eps))


def sensitivity(pred: np.ndarray, target: np.ndarray, label: int = 1, eps: float = 1e-8) -> float:
    p = pred == label
    t = target == label
    tp = np.logical_and(p, t).sum()
    fn = np.logical_and(~p, t).sum()
    return float((tp + eps) / (tp + fn + eps))


def specificity(pred: np.ndarray, target: np.ndarray, label: int = 1, eps: float = 1e-8) -> float:
    p = pred == label
    t = target == label
    tn = np.logical_and(~p, ~t).sum()
    fp = np.logical_and(p, ~t).sum()
    return float((tn + eps) / (tn + fp + eps))


def surface_points(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return np.empty((0, 3), dtype=np.float32)
    eroded = binary_erosion(mask)
    surface = np.logical_xor(mask, eroded)
    return np.argwhere(surface).astype(np.float32)


def hausdorff_distance(pred: np.ndarray, target: np.ndarray, label: int = 1) -> float:
    p = surface_points(pred == label)
    t = surface_points(target == label)
    if len(p) == 0 or len(t) == 0:
        return float("inf")
    return float(max(directed_hausdorff(p, t)[0], directed_hausdorff(t, p)[0]))


def average_surface_distance(pred: np.ndarray, target: np.ndarray, label: int = 1) -> float:
    from scipy.spatial import cKDTree
    p = surface_points(pred == label)
    t = surface_points(target == label)
    if len(p) == 0 or len(t) == 0:
        return float("inf")
    tree_t = cKDTree(t)
    tree_p = cKDTree(p)
    d_pt, _ = tree_t.query(p)
    d_tp, _ = tree_p.query(t)
    return float((d_pt.mean() + d_tp.mean()) / 2.0)


def compute_all_metrics(pred: np.ndarray, target: np.ndarray, label: int = 1) -> dict:
    return {
        "dice": dice_score(pred, target, label),
        "iou": iou_score(pred, target, label),
        "sensitivity": sensitivity(pred, target, label),
        "specificity": specificity(pred, target, label),
        "hausdorff": hausdorff_distance(pred, target, label),
        "average_surface_distance": average_surface_distance(pred, target, label),
    }
