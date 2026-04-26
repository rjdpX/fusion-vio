from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34


class PoseHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CorrelationBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels + 1, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, hidden_dim)

    def forward(self, feat0: torch.Tensor, feat1: torch.Tensor) -> torch.Tensor:
        corr = torch.sum(F.normalize(feat0, dim=1) * F.normalize(feat1, dim=1), dim=1, keepdim=True)
        diff = torch.abs(feat1 - feat0)
        fused = self.net(torch.cat([diff, corr], dim=1)).flatten(1)
        return self.proj(fused)


class VisualEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, pretrained: bool = False, per_axis_uncertainty: bool = False):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)
        self.stem = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.corr = CorrelationBlock(512, hidden_dim)
        self.proj = nn.Linear(512 * 2 + hidden_dim, hidden_dim)
        self.planar_head = PoseHead(hidden_dim, hidden_dim, 4, dropout)
        self.residual_head = PoseHead(hidden_dim, hidden_dim, 2, dropout)
        self.warp_head = PoseHead(hidden_dim, hidden_dim, 4, dropout)
        self.per_axis_uncertainty = per_axis_uncertainty
        self.uncertainty_head = PoseHead(hidden_dim, hidden_dim, 6 if per_axis_uncertainty else 2, dropout)
        self.content_head = PoseHead(hidden_dim, hidden_dim, 1, dropout)

    def forward(self, image0: torch.Tensor, image1: torch.Tensor) -> dict[str, torch.Tensor]:
        f0 = self.stem(image0)
        f1 = self.stem(image1)
        p0 = self.pool(f0).flatten(1)
        p1 = self.pool(f1).flatten(1)
        corr_feat = self.corr(f0, f1)
        feat = self.proj(torch.cat([p0, p1, corr_feat], dim=1))

        planar = self.planar_head(feat)
        roll_pitch = self.residual_head(feat)
        pose = torch.cat(
            [
                planar[:, 0:1],
                planar[:, 1:2],
                planar[:, 2:3],
                roll_pitch[:, 0:1],
                roll_pitch[:, 1:2],
                planar[:, 3:4],
            ],
            dim=1,
        )
        logvar = self.uncertainty_head(feat).clamp(-4.0, 3.0)
        content = torch.sigmoid(self.content_head(feat))
        planar_pose = torch.cat([planar[:, 0:1], planar[:, 1:2], planar[:, 2:3], planar[:, 3:4]], dim=1)
        warp = self.warp_head(feat)
        return {
            "feature": feat,
            "pose": pose,
            "planar_pose": planar_pose,
            "residual_pose": roll_pitch,
            "warp": warp,
            "logvar": logvar,
            "content": content,
        }


class IMUEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, per_axis_uncertainty: bool = False):
        super().__init__()
        self.input = nn.Linear(6, hidden_dim)
        self.rnn = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.out = nn.Linear(hidden_dim * 2, hidden_dim)
        self.pose_head = PoseHead(hidden_dim, hidden_dim, 6, dropout)
        self.uncertainty_head = PoseHead(hidden_dim, hidden_dim, 6 if per_axis_uncertainty else 2, dropout)
        self.bias_head = PoseHead(hidden_dim, hidden_dim, 6, dropout)

    def forward(self, imu: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.input(imu)
        seq, _ = self.rnn(x)
        weights = torch.softmax(self.attn(seq), dim=1)
        pooled = (seq * weights).sum(dim=1)
        feat = self.out(pooled)
        pose = self.pose_head(feat)
        logvar = self.uncertainty_head(feat).clamp(-4.0, 3.0)
        bias = 0.05 * self.bias_head(feat)
        return {"feature": feat, "pose": pose, "logvar": logvar, "bias": bias}


class VisionOnlyNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        pretrained_visual: bool = False,
        per_axis_uncertainty: bool = False,
        predict_uncertainty: bool = True,
    ):
        super().__init__()
        self.visual = VisualEncoder(hidden_dim, dropout, pretrained_visual, per_axis_uncertainty)
        self.predict_uncertainty = predict_uncertainty

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = self.visual(batch["image0"], batch["image1"])
        result = {"pose": out["pose"], "content": out["content"]}
        if self.predict_uncertainty:
            result["logvar"] = out["logvar"]
        return result


class IMUOnlyNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        per_axis_uncertainty: bool = False,
        predict_uncertainty: bool = True,
    ):
        super().__init__()
        self.imu = IMUEncoder(hidden_dim, dropout, per_axis_uncertainty)
        self.predict_uncertainty = predict_uncertainty

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = self.imu(batch["imu"])
        pose = out["pose"] + out["bias"]
        result = {"pose": pose, "bias": out["bias"]}
        if self.predict_uncertainty:
            result["logvar"] = out["logvar"]
        return result


class FusionNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        pretrained_visual: bool = False,
        per_axis_uncertainty: bool = False,
        predict_uncertainty: bool = True,
        use_uncertainty_fusion: bool = True,
    ):
        super().__init__()
        self.visual = VisualEncoder(hidden_dim, dropout, pretrained_visual, per_axis_uncertainty)
        self.imu = IMUEncoder(hidden_dim, dropout, per_axis_uncertainty)
        self.per_axis_uncertainty = per_axis_uncertainty
        self.predict_uncertainty = predict_uncertainty
        self.use_uncertainty_fusion = use_uncertainty_fusion and predict_uncertainty
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=dropout, batch_first=True)
        aux_dim = 12 if per_axis_uncertainty else 4
        self.feature_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + aux_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.residual_head = PoseHead(hidden_dim, hidden_dim, 6, dropout)
        self.uncertainty_head = PoseHead(hidden_dim, hidden_dim, 6 if per_axis_uncertainty else 2, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        v = self.visual(batch["image0"], batch["image1"])
        i = self.imu(batch["imu"])

        tokens = torch.stack([v["feature"], i["feature"]], dim=1)
        fused_tokens, _ = self.cross_attn(tokens, tokens, tokens, need_weights=False)
        v2, i2 = fused_tokens[:, 0], fused_tokens[:, 1]

        aux = torch.cat([v["logvar"], i["logvar"]], dim=1) if self.use_uncertainty_fusion else torch.zeros(
            v["feature"].shape[0],
            12 if self.per_axis_uncertainty else 4,
            device=v["feature"].device,
            dtype=v["feature"].dtype,
        )
        gate = self.feature_gate(torch.cat([v2, i2, aux], dim=1))
        z = gate * v2 + (1.0 - gate) * i2

        imu_pose = i["pose"] + i["bias"]
        if self.use_uncertainty_fusion:
            vis_prec = torch.exp(-v["logvar"])
            imu_prec = torch.exp(-i["logvar"])
        else:
            vis_prec = torch.ones_like(v["pose"])
            imu_prec = torch.ones_like(imu_pose)

        if self.per_axis_uncertainty and self.use_uncertainty_fusion:
            prior_pose = (vis_prec * v["pose"] + imu_prec * imu_pose) / (vis_prec + imu_prec + 1e-6)
        else:
            if self.use_uncertainty_fusion:
                trans_prior = (
                    vis_prec[:, 0:1] * v["pose"][:, :3] + imu_prec[:, 0:1] * imu_pose[:, :3]
                ) / (vis_prec[:, 0:1] + imu_prec[:, 0:1] + 1e-6)
                rot_prior = (
                    vis_prec[:, 1:2] * v["pose"][:, 3:] + imu_prec[:, 1:2] * imu_pose[:, 3:]
                ) / (vis_prec[:, 1:2] + imu_prec[:, 1:2] + 1e-6)
                prior_pose = torch.cat([trans_prior, rot_prior], dim=1)
            else:
                prior_pose = 0.5 * (v["pose"] + imu_pose)

        residual = 0.5 * self.residual_head(z)
        pose = prior_pose + residual
        logvar = None
        if self.predict_uncertainty:
            logvar = (
                -torch.log(vis_prec + imu_prec + 1e-6) + self.uncertainty_head(z).clamp(-1.0, 1.0)
            ).clamp(-4.0, 3.0)

        result = {
            "pose": pose,
            "visual_pose": v["pose"],
            "visual_planar_pose": v["planar_pose"],
            "visual_residual_pose": v["residual_pose"],
            "visual_warp": v["warp"],
            "visual_logvar": v["logvar"],
            "imu_pose": imu_pose,
            "imu_logvar": i["logvar"],
            "content": v["content"],
        }
        if logvar is not None:
            result["logvar"] = logvar
        return result


def build_model(
    mode: str,
    hidden_dim: int,
    dropout: float,
    pretrained_visual: bool = False,
    per_axis_uncertainty: bool = False,
    predict_uncertainty: bool = True,
    use_uncertainty_fusion: bool = True,
) -> nn.Module:
    if mode == "vision":
        return VisionOnlyNet(hidden_dim, dropout, pretrained_visual, per_axis_uncertainty, predict_uncertainty)
    if mode == "imu":
        return IMUOnlyNet(hidden_dim, dropout, per_axis_uncertainty, predict_uncertainty)
    if mode == "fusion":
        return FusionNet(
            hidden_dim,
            dropout,
            pretrained_visual,
            per_axis_uncertainty,
            predict_uncertainty,
            use_uncertainty_fusion,
        )
    raise ValueError(f"Unknown mode: {mode}")
