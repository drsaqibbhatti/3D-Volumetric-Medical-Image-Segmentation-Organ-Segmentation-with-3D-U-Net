from __future__ import annotations

from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from med3d.data.dataset import MedicalVolumeDataset
from med3d.models.unet3d import build_model
from med3d.training.losses import DiceCELoss
from med3d.training.metrics import dice_score
from med3d.utils.config import ensure_dir
from med3d.utils.seed import set_seed


def get_device(cfg: dict):
    requested = cfg["training"].get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def validate(model, loader, device):
    model.eval()
    dices = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            logits = model(image)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            gt = mask.cpu().numpy()
            for p, g in zip(pred, gt):
                dices.append(dice_score(p, g, label=1))
    return float(sum(dices) / max(1, len(dices)))


def train(cfg: dict):
    set_seed(cfg.get("project", {}).get("seed", 42))
    out_dir = ensure_dir(cfg["project"].get("output_dir", "outputs"))
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    log_dir = ensure_dir(out_dir / "logs")

    train_ds = MedicalVolumeDataset(cfg["data"]["train_images_dir"], cfg["data"]["train_labels_dir"], cfg, training=True)
    val_ds = MedicalVolumeDataset(cfg["data"].get("val_images_dir", cfg["data"]["train_images_dir"]), cfg["data"].get("val_labels_dir", cfg["data"]["train_labels_dir"]), cfg, training=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["training"].get("batch_size", 1), shuffle=True, num_workers=cfg["training"].get("num_workers", 2))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg["training"].get("num_workers", 2))

    device = get_device(cfg)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"].get("learning_rate", 2e-4), weight_decay=cfg["training"].get("weight_decay", 1e-5))
    criterion = DiceCELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["training"].get("amp", True) and device.type == "cuda")

    best_dice = -1.0
    patience = cfg["training"].get("early_stopping_patience", 20)
    bad_epochs = 0
    history = []

    for epoch in range(1, cfg["training"].get("epochs", 100) + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(image)
                loss = criterion(logits, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item())
            pbar.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / max(1, len(train_loader))
        val_dice = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": avg_loss, "val_dice": val_dice}
        history.append(row)
        print(row)

        if val_dice > best_dice:
            best_dice = val_dice
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "best_dice": best_dice}, ckpt_dir / "best_model.pt")
        else:
            bad_epochs += 1

        if epoch % cfg["training"].get("save_every", 10) == 0:
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, ckpt_dir / f"epoch_{epoch}.pt")

        with open(log_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if bad_epochs >= patience:
            print(f"Early stopping after {patience} epochs without improvement.")
            break

    return ckpt_dir / "best_model.pt"
