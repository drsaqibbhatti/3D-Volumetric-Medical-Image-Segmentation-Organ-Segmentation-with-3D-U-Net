from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from med3d.data.io import load_medical_image, save_nifti_zyx
from med3d.data.preprocess import preprocess_volume
from med3d.models.unet3d import build_model


def load_checkpoint_model(checkpoint_path: str | Path, cfg: dict, device):
    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def _slices_for_dim(size: int, roi: int, overlap: float):
    if size <= roi:
        return [0]
    stride = max(1, int(roi * (1 - overlap)))
    starts = list(range(0, size - roi + 1, stride))
    if starts[-1] != size - roi:
        starts.append(size - roi)
    return starts


def sliding_window_predict(model, volume: np.ndarray, cfg: dict, device) -> np.ndarray:
    roi = cfg["inference"].get("roi_size", cfg["data"].get("patch_size", [96, 96, 96]))
    overlap = cfg["inference"].get("overlap", 0.5)
    num_classes = cfg["data"].get("num_classes", cfg["model"].get("out_channels", 2))
    d, h, w = volume.shape
    rd, rh, rw = roi
    pad_d, pad_h, pad_w = max(0, rd - d), max(0, rh - h), max(0, rw - w)
    pad_width = [(pad_d // 2, pad_d - pad_d // 2), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)]
    vol = np.pad(volume, pad_width, mode="constant") if any(sum(p) > 0 for p in pad_width) else volume
    D, H, W = vol.shape
    probs = np.zeros((num_classes, D, H, W), dtype=np.float32)
    counts = np.zeros((1, D, H, W), dtype=np.float32)

    with torch.no_grad():
        for z in _slices_for_dim(D, rd, overlap):
            for y in _slices_for_dim(H, rh, overlap):
                for x in _slices_for_dim(W, rw, overlap):
                    patch = vol[z:z + rd, y:y + rh, x:x + rw]
                    t = torch.from_numpy(patch[None, None].astype(np.float32)).to(device)
                    out = torch.softmax(model(t), dim=1)[0].cpu().numpy()
                    probs[:, z:z + rd, y:y + rh, x:x + rw] += out
                    counts[:, z:z + rd, y:y + rh, x:x + rw] += 1
    probs /= np.maximum(counts, 1e-6)
    pred = np.argmax(probs, axis=0).astype(np.uint8)
    z0, y0, x0 = pad_width[0][0], pad_width[1][0], pad_width[2][0]
    return pred[z0:z0 + d, y0:y0 + h, x0:x0 + w]


def predict_image(cfg: dict, checkpoint: str | Path, image_path: str | Path, output_path: str | Path | None = None):
    device_name = cfg["training"].get("device", "cuda")
    device = torch.device("cuda" if device_name == "cuda" and torch.cuda.is_available() else "cpu")
    model = load_checkpoint_model(checkpoint, cfg, device)
    volume, meta = load_medical_image(image_path)
    volume, new_meta = preprocess_volume(volume, meta, cfg, is_label=False)
    if cfg.get("inference", {}).get("sliding_window", True):
        pred = sliding_window_predict(model, volume, cfg, device)
    else:
        with torch.no_grad():
            t = torch.from_numpy(volume[None, None].astype(np.float32)).to(device)
            logits = model(t)
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    if output_path:
        save_nifti_zyx(pred, output_path, meta)
    return pred, new_meta
