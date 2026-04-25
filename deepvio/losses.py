from __future__ import annotations

import torch
from torch import nn


class PoseLoss(nn.Module):
    def __init__(self, trans_weight: float = 1.0, rot_weight: float = 12.0):
        super().__init__()
        self.trans_weight = trans_weight
        self.rot_weight = rot_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")

    def forward(self, pred: torch.Tensor | dict[str, torch.Tensor], target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        if isinstance(pred, dict):
            pose = pred["pose"]
            logvar = pred.get("logvar")
            aux_loss = pose.new_zeros(())
            if "visual_pose" in pred and "imu_pose" in pred:
                vis_cons = self.smooth_l1(pred["visual_pose"], pose.detach()).mean()
                imu_cons = self.smooth_l1(pred["imu_pose"], pose.detach()).mean()
                aux_loss = 0.02 * (vis_cons + imu_cons)
            if "content" in pred:
                aux_loss = aux_loss + 0.01 * (1.0 - pred["content"].mean())
        else:
            pose = pred
            logvar = None
            aux_loss = target.new_zeros(())

        lt = self.smooth_l1(pose[:, :3], target[:, :3]).mean(dim=1)
        lr = self.smooth_l1(pose[:, 3:], target[:, 3:]).mean(dim=1)
        if logvar is None:
            loss = self.trans_weight * lt.mean() + self.rot_weight * lr.mean() + aux_loss
        else:
            loss_t = (torch.exp(-logvar[:, 0]) * lt + logvar[:, 0]).mean()
            loss_r = (torch.exp(-logvar[:, 1]) * lr + logvar[:, 1]).mean()
            loss = self.trans_weight * loss_t + self.rot_weight * loss_r + aux_loss
        return loss, {"loss_t": float(lt.mean().detach()), "loss_r": float(lr.mean().detach())}
