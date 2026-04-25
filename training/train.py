"""
train.py
--------
Training with decoupled loss:
  - Translation: L2 loss (MSE on tx, ty, tz)
  - Rotation: quaternion distance loss (1 - |q_pred . q_gt|)

The quaternion dot-product loss measures geodesic distance on SO(3).
It's more geometrically meaningful than MSE on quaternion components
because q and -q represent the same rotation.

Usage:
    python train.py --mode vision --epochs 150
    python train.py --mode imu --epochs 150
    python train.py --mode visual_inertial --epochs 150
"""

import os
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from networks import VisionNet, IMUNet, VisualInertialNet
from dataloaders import (VisionOnlyDataset, IMUOnlyDataset, VisualInertialDataset,
                         VisionOnlyPreloaded, IMUOnlyPreloaded, VisualInertialPreloaded)

PROJECT_ROOT = "/home/yami/Downloads/Group9_p4"
MODELS_DIR = os.path.join(PROJECT_ROOT, "Code", "Phase2", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


class DecoupledPoseLoss(nn.Module):
    """
    L_total = alpha * L_trans + beta * L_rot

    L_trans = MSE(t_pred, t_gt)
    L_rot   = mean(1 - |q_pred . q_gt|)

    The quaternion loss handles the q/-q ambiguity and measures
    actual angular distance rather than component-wise difference.
    """
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, target):
        # Translation: standard L2
        t_pred = pred[:, :3]
        t_gt = target[:, :3]
        loss_trans = torch.mean((t_pred - t_gt) ** 2)

        # Rotation: quaternion geodesic distance
        q_pred = pred[:, 3:]
        q_gt = target[:, 3:]

        # Normalize both to unit quaternions
        q_pred = q_pred / (torch.norm(q_pred, dim=1, keepdim=True) + 1e-8)
        q_gt = q_gt / (torch.norm(q_gt, dim=1, keepdim=True) + 1e-8)

        # Dot product — measures alignment (1.0 = identical)
        dot = torch.abs(torch.sum(q_pred * q_gt, dim=1))
        dot = torch.clamp(dot, 0.0, 1.0)

        loss_rot = torch.mean(1.0 - dot)

        return self.alpha * loss_trans + self.beta * loss_rot, loss_trans.item(), loss_rot.item()


def train_one_epoch(model, loader, optimizer, criterion, device, mode):
    model.train()
    total_loss = 0.0
    total_t_loss = 0.0
    total_r_loss = 0.0
    n = 0

    for batch in loader:
        if mode == "vision":
            x, label = batch
            x = x.to(device)
            label = label.to(device)
            pred = model(x)
        elif mode == "imu":
            x, label = batch
            x = x.to(device)
            label = label.to(device)
            pred = model(x)
        elif mode == "visual_inertial":
            img, imu, label = batch
            img = img.to(device)
            imu = imu.to(device)
            label = label.to(device)
            pred = model(img, imu)

        loss, t_loss, r_loss = criterion(pred, label)

        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_t_loss += t_loss
        total_r_loss += r_loss
        n += 1

    return total_loss / n, total_t_loss / n, total_r_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, mode):
    model.eval()
    total_loss = 0.0
    total_t_loss = 0.0
    total_r_loss = 0.0
    n = 0

    all_preds = []
    all_labels = []

    for batch in loader:
        if mode == "vision":
            x, label = batch
            x = x.to(device)
            label = label.to(device)
            pred = model(x)
        elif mode == "imu":
            x, label = batch
            x = x.to(device)
            label = label.to(device)
            pred = model(x)
        elif mode == "visual_inertial":
            img, imu, label = batch
            img = img.to(device)
            imu = imu.to(device)
            label = label.to(device)
            pred = model(img, imu)

        loss, t_loss, r_loss = criterion(pred, label)
        total_loss += loss.item()
        total_t_loss += t_loss
        total_r_loss += r_loss
        n += 1

        all_preds.append(pred.cpu().numpy())
        all_labels.append(label.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    trans_rmse = np.sqrt(np.mean((all_preds[:, :3] - all_labels[:, :3]) ** 2))

    return total_loss / n, total_t_loss / n, total_r_loss / n, trans_rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True,
                        choices=["vision", "imu", "visual_inertial"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Translation loss weight")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Rotation loss weight")
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Mode:   {args.mode}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch:  {args.batch_size}")
    print(f"LR:     {args.lr}")
    print(f"Loss:   alpha={args.alpha} (trans), beta={args.beta} (rot)")
    print()

    if args.mode == "vision":
        train_ds = VisionOnlyPreloaded("train", device)
        val_ds = VisionOnlyPreloaded("val", device)
        model = VisionNet().to(device)
    elif args.mode == "imu":
        train_ds = IMUOnlyPreloaded("train", device)
        val_ds = IMUOnlyPreloaded("val", device)
        model = IMUNet().to(device)
    elif args.mode == "visual_inertial":
        train_ds = VisualInertialPreloaded("train", device)
        val_ds = VisualInertialPreloaded("val", device)
        model = VisualInertialNet().to(device)

    # num_workers=0 and pin_memory=False because data is already on GPU
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples:   {len(val_ds)}")
    params = sum(p.numel() for p in model.parameters())
    print(f"Model params:  {params:,}")
    print()

    criterion = DecoupledPoseLoss(alpha=args.alpha, beta=args.beta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7
    )

    best_val_loss = float('inf')
    patience_counter = 0
    save_path = os.path.join(MODELS_DIR, f"{args.mode}_best.pth")

    print(f"{'Ep':>4}  {'Train':>10}  {'T_loss':>8}  {'R_loss':>8}  "
          f"{'Val':>10}  {'T_loss':>8}  {'R_loss':>8}  {'RMSE':>8}  {'LR':>9}  {'Time':>5}")
    print("-" * 100)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_t, tr_r = train_one_epoch(model, train_loader, optimizer, criterion, device, args.mode)
        val_loss, val_t, val_r, val_rmse = evaluate(model, val_loader, criterion, device, args.mode)

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        print(f"{epoch:4d}  {tr_loss:10.6f}  {tr_t:8.5f}  {tr_r:8.5f}  "
              f"{val_loss:10.6f}  {val_t:8.5f}  {val_r:8.5f}  {val_rmse:8.5f}  {lr:9.2e}  {elapsed:4.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_trans_rmse': val_rmse,
                'mode': args.mode,
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print(f"\nBest val loss: {best_val_loss:.6f}")
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()