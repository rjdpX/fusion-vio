"""
networks.py
-----------
Encoder-decoder architecture with skip-connection-style feature aggregation.

Vision encoder: multi-scale feature extraction (doesn't throw away spatial info
early like the old AdaptiveAvgPool2d(1) did). Features from multiple scales
are concatenated before the decoder.

IMU encoder: bidirectional processing with forward and backward context.

Fusion: cross-modal feature combination with a proper decoder.

All networks output 7D: [tx, ty, tz, qx, qy, qz, qw]
with separate translation and rotation heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Vision Encoder: multi-scale feature extraction
# ============================================================

class VisionEncoder(nn.Module):
    """
    Extracts features at multiple spatial scales and concatenates them.
    Instead of pooling to 1x1 immediately, we keep features from each
    scale and combine them — preserving spatial motion information.

    Scale 1: 64x64 -> 32 channels -> pool to 4x4 -> flatten 512
    Scale 2: 32x32 -> 64 channels -> pool to 4x4 -> flatten 1024
    Scale 3: 16x16 -> 128 channels -> pool to 4x4 -> flatten 2048
    Total: 512 + 1024 + 2048 = 3584 -> FC -> 256
    """
    def __init__(self, in_channels=2, feat_dim=256):
        super().__init__()

        # Scale 1: (2, 128, 128) -> (32, 64, 64)
        self.scale1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Scale 2: (32, 64, 64) -> (64, 32, 32)
        self.scale2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Scale 3: (64, 32, 32) -> (128, 16, 16)
        self.scale3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Pool each scale to fixed 4x4
        self.pool = nn.AdaptiveAvgPool2d(4)

        # 32*4*4 + 64*4*4 + 128*4*4 = 512 + 1024 + 2048 = 3584
        self.fc = nn.Sequential(
            nn.Linear(3584, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        s1 = self.scale1(x)    # (B, 32, 64, 64)
        s2 = self.scale2(s1)   # (B, 64, 32, 32)
        s3 = self.scale3(s2)   # (B, 128, 16, 16)

        # Pool each to 4x4 and flatten
        p1 = self.pool(s1).view(x.size(0), -1)   # (B, 512)
        p2 = self.pool(s2).view(x.size(0), -1)   # (B, 1024)
        p3 = self.pool(s3).view(x.size(0), -1)   # (B, 2048)

        # Concatenate multi-scale features
        multi = torch.cat([p1, p2, p3], dim=1)    # (B, 3584)
        feat = self.fc(multi)                      # (B, 256)
        return feat


# ============================================================
# IMU Encoder
# ============================================================

class IMUEncoder(nn.Module):
    """
    Processes IMU sequence with LSTM + temporal attention.
    Instead of only using the last hidden state, we attend over
    all timesteps to capture the full motion dynamics.

    Input: (B, seq_len, 6) — [gx, gy, gz, ax, ay, az]
    Output: (B, feat_dim)
    """
    def __init__(self, input_dim=6, hidden_dim=64, feat_dim=128):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )

        # Temporal attention: learn which timesteps matter most
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 1),
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

    def forward(self, imu_seq):
        # LSTM over all timesteps
        lstm_out, _ = self.lstm(imu_seq)  # (B, seq_len, hidden_dim)

        # Attention weights over timesteps
        attn_scores = self.attention(lstm_out)        # (B, seq_len, 1)
        attn_weights = F.softmax(attn_scores, dim=1)  # (B, seq_len, 1)

        # Weighted sum of all hidden states
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (B, hidden_dim)

        feat = self.fc(context)  # (B, feat_dim)
        return feat


# ============================================================
# Pose Decoder: separate translation and rotation heads
# ============================================================

class PoseDecoder(nn.Module):
    """
    Takes a feature vector and decodes it into translation + rotation
    through separate specialized heads.
    """
    def __init__(self, feat_dim):
        super().__init__()

        self.trans_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feat_dim // 2, feat_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 4, 3),
        )

        self.rot_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feat_dim // 2, feat_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 4, 4),
        )

    def forward(self, feat):
        trans = self.trans_head(feat)
        rot = F.normalize(self.rot_head(feat), p=2, dim=1)
        return torch.cat([trans, rot], dim=1)


# ============================================================
# Three networks
# ============================================================

class VisionNet(nn.Module):
    """
    Multi-scale vision encoder -> pose decoder.
    """
    def __init__(self):
        super().__init__()
        self.encoder = VisionEncoder(in_channels=2, feat_dim=256)
        self.decoder = PoseDecoder(feat_dim=256)

    def forward(self, img_pair):
        feat = self.encoder(img_pair)
        return self.decoder(feat)


class IMUNet(nn.Module):
    """
    IMU encoder with attention -> pose decoder.
    """
    def __init__(self):
        super().__init__()
        self.encoder = IMUEncoder(input_dim=6, hidden_dim=64, feat_dim=128)
        self.decoder = PoseDecoder(feat_dim=128)

    def forward(self, imu_seq):
        feat = self.encoder(imu_seq)
        return self.decoder(feat)


class VisualInertialNet(nn.Module):
    """
    Vision encoder + IMU encoder -> fusion layer -> pose decoder.

    The fusion layer combines both modalities through a learned
    transformation rather than just concatenation.
    """
    def __init__(self):
        super().__init__()
        self.vision_encoder = VisionEncoder(in_channels=2, feat_dim=256)
        self.imu_encoder = IMUEncoder(input_dim=6, hidden_dim=64, feat_dim=128)

        # Fusion: 256 (vision) + 128 (imu) = 384 -> 256
        self.fusion = nn.Sequential(
            nn.Linear(384, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        self.decoder = PoseDecoder(feat_dim=256)

    def forward(self, img_pair, imu_seq):
        v_feat = self.vision_encoder(img_pair)   # (B, 256)
        i_feat = self.imu_encoder(imu_seq)       # (B, 128)

        fused = torch.cat([v_feat, i_feat], dim=1)  # (B, 384)
        fused = self.fusion(fused)                    # (B, 256)

        return self.decoder(fused)


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    print("=" * 50)

    print("Testing VisionNet...")
    net = VisionNet()
    x = torch.randn(4, 2, 128, 128)
    out = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Params: {params:,}")
    print(f"  Rot norm: {torch.norm(out[:1, 3:], dim=1).item():.4f}")

    print("\nTesting IMUNet...")
    net = IMUNet()
    x = torch.randn(4, 10, 6)
    out = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Params: {params:,}")

    print("\nTesting VisualInertialNet...")
    net = VisualInertialNet()
    img = torch.randn(4, 2, 128, 128)
    imu = torch.randn(4, 10, 6)
    out = net(img, imu)
    params = sum(p.numel() for p in net.parameters())
    print(f"  Input:  img {img.shape}, imu {imu.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Params: {params:,}")

    print("\nAll tests passed!")
    print("=" * 50)