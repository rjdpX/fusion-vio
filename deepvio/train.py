from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from deepvio.config import load_config
from deepvio.data.dataset import VIODataset
from deepvio.losses import PoseLoss
from deepvio.models.networks import build_model
from deepvio.utils.misc import seed_everything, setup_torch


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def clean_state_dict(state_dict: dict) -> dict:
    if any(k.startswith("_orig_mod.") for k in state_dict):
        return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    return state_dict


@torch.no_grad()
def validate(model, loader, criterion, device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        batch = to_device(batch, device)
        pred = model(batch)
        loss, _ = criterion(pred, batch["target"])
        total += float(loss) * batch["target"].shape[0]
        count += batch["target"].shape[0]
    model.train()
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    seed_everything(int(cfg["seed"]))
    setup_torch(bool(cfg["training"].get("tf32", True)))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg["output_dir"]) / cfg["experiment"]
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(out_dir / "tb")

    train_set = VIODataset(
        cfg["data"]["root"],
        "train",
        cfg["data"]["image_size"],
        cfg["data"]["imu_window"],
        augment=bool(cfg["data"].get("augment", False)),
    )
    val_set = VIODataset(cfg["data"]["root"], "val", cfg["data"]["image_size"], cfg["data"]["imu_window"])
    num_workers = int(cfg["data"]["num_workers"])
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(cfg["data"]["pin_memory"]) and device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg["data"]["persistent_workers"])
    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_set, batch_size=int(cfg["training"]["batch_size"]), shuffle=False, **loader_kwargs)

    model = build_model(
        cfg["mode"],
        int(cfg["model"]["hidden_dim"]),
        float(cfg["model"]["dropout"]),
        bool(cfg["model"].get("pretrained_visual", False)),
    ).to(device)
    init_ckpt = cfg["training"].get("init_checkpoint")
    if init_ckpt:
        ckpt = torch.load(init_ckpt, map_location="cpu")
        model.load_state_dict(clean_state_dict(ckpt["model"]), strict=True)
    if bool(cfg["training"].get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    criterion = PoseLoss(float(cfg["loss"]["trans_weight"]), float(cfg["loss"]["rot_weight"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["training"]["epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["training"]["amp"]) and device.type == "cuda")

    best_val = float("inf")
    bad_epochs = 0
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"{cfg['experiment']} epoch {epoch}")
        for step, batch in enumerate(pbar, start=1):
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                pred = model(batch)
                loss, parts = criterion(pred, batch["target"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            pbar.set_postfix(loss=running / step, lt=parts["loss_t"], lr=parts["loss_r"])
        scheduler.step()

        train_loss = running / max(len(train_loader), 1)
        val_loss = validate(model, val_loader, criterion, device)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": cfg,
            "val_loss": val_loss,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save(ckpt, out_dir / "best.pt")
        else:
            bad_epochs += 1
        print(f"epoch={epoch} train={train_loss:.6f} val={val_loss:.6f} best={best_val:.6f}")
        if bad_epochs >= int(cfg["training"]["early_stop_patience"]):
            break

    writer.close()


if __name__ == "__main__":
    main()
