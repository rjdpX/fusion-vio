from __future__ import annotations

import torch
from torch import nn


class PoseLoss(nn.Module):
    def __init__(
        self,
        trans_weight: float = 1.0,
        rot_weight: float = 12.0,
        use_uncertainty: bool = True,
        visual_planar_aux_weight: float = 0.0,
        visual_residual_aux_weight: float = 0.0,
        visual_warp_aux_weight: float = 0.0,
        imu_aux_weight: float = 0.0,
    ):
        super().__init__()
        self.trans_weight = trans_weight
        self.rot_weight = rot_weight
        self.use_uncertainty = use_uncertainty
        self.visual_planar_aux_weight = visual_planar_aux_weight
        self.visual_residual_aux_weight = visual_residual_aux_weight
        self.visual_warp_aux_weight = visual_warp_aux_weight
        self.imu_aux_weight = imu_aux_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")

    def forward(
        self,
        pred: torch.Tensor | dict[str, torch.Tensor],
        target: torch.Tensor,
        warp_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if isinstance(pred, dict):
            pose = pred["pose"]
            logvar = pred.get("logvar") if self.use_uncertainty else None
            aux_loss = pose.new_zeros(())
            if "visual_pose" in pred and "imu_pose" in pred:
                vis_cons = self.smooth_l1(pred["visual_pose"], pose.detach()).mean()
                imu_cons = self.smooth_l1(pred["imu_pose"], pose.detach()).mean()
                aux_loss = 0.02 * (vis_cons + imu_cons)
            if self.visual_planar_aux_weight > 0.0 and "visual_planar_pose" in pred:
                planar_target = torch.cat([target[:, 0:1], target[:, 1:2], target[:, 2:3], target[:, 5:6]], dim=1)
                vis_planar = self.smooth_l1(pred["visual_planar_pose"], planar_target).mean()
                aux_loss = aux_loss + self.visual_planar_aux_weight * vis_planar
            if self.visual_residual_aux_weight > 0.0 and "visual_residual_pose" in pred:
                vis_resid = self.smooth_l1(pred["visual_residual_pose"], target[:, 3:5]).mean()
                aux_loss = aux_loss + self.visual_residual_aux_weight * vis_resid
            if self.visual_warp_aux_weight > 0.0 and warp_target is not None and "visual_warp" in pred:
                vis_warp = self.smooth_l1(pred["visual_warp"], warp_target).mean()
                aux_loss = aux_loss + self.visual_warp_aux_weight * vis_warp
            if self.imu_aux_weight > 0.0 and "imu_pose" in pred:
                imu_aux = self.smooth_l1(pred["imu_pose"], target).mean()
                aux_loss = aux_loss + self.imu_aux_weight * imu_aux
            if "content" in pred:
                aux_loss = aux_loss + 0.01 * (1.0 - pred["content"].mean())
        else:
            pose = pred
            logvar = None
            aux_loss = target.new_zeros(())

        lt_axes = self.smooth_l1(pose[:, :3], target[:, :3])
        lr_axes = self.smooth_l1(pose[:, 3:], target[:, 3:])
        lt = lt_axes.mean(dim=1)
        lr = lr_axes.mean(dim=1)
        if logvar is None:
            loss = self.trans_weight * lt.mean() + self.rot_weight * lr.mean() + aux_loss
        elif logvar.shape[1] == 6:
            loss_t = (torch.exp(-logvar[:, :3]) * lt_axes + logvar[:, :3]).mean()
            loss_r = (torch.exp(-logvar[:, 3:]) * lr_axes + logvar[:, 3:]).mean()
            loss = self.trans_weight * loss_t + self.rot_weight * loss_r + aux_loss
        else:
            loss_t = (torch.exp(-logvar[:, 0]) * lt + logvar[:, 0]).mean()
            loss_r = (torch.exp(-logvar[:, 1]) * lr + logvar[:, 1]).mean()
            loss = self.trans_weight * loss_t + self.rot_weight * loss_r + aux_loss
        return loss, {"loss_t": float(lt.mean().detach()), "loss_r": float(lr.mean().detach())}
