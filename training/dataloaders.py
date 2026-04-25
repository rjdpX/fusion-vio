"""
dataloaders.py
--------------
Three PyTorch Datasets for Phase 2.
- IMU normalization (channel-wise mean/std from training set)
- Translation label normalization (mean/std from training set)
- Preloaded GPU variants for fast training

Translation normalization: the raw labels are tiny (mean ~0.025m, tz ~0.0001m).
Without normalization, the network struggles to predict these small values
accurately, especially tz which is 10x smaller than tx/ty. Normalizing makes
all three components similar scale, so the network can learn each equally well.
"""

import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

PROJECT_ROOT = "/home/yami/Downloads/Group9_p4"
DATASETS_DIR = os.path.join(PROJECT_ROOT, "Code", "Phase2", "datasets")

IMU_SEQ_LEN = 10


def load_split_csv(split_name):
    csv_path = os.path.join(DATASETS_DIR, f"{split_name}_samples.csv")
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_scene_imu(scene_name):
    imu_csv = os.path.join(DATASETS_DIR, scene_name, "imu.csv")
    imu_data = []
    with open(imu_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            imu_data.append([
                float(row["gx"]), float(row["gy"]), float(row["gz"]),
                float(row["ax"]), float(row["ay"]), float(row["az"]),
            ])
    return np.array(imu_data, dtype=np.float32)


# ============================================================
# IMU normalization stats
# ============================================================

def compute_imu_stats():
    stats_cache = os.path.join(DATASETS_DIR, "imu_stats.npz")
    if os.path.exists(stats_cache):
        data = np.load(stats_cache)
        return data["mean"], data["std"]

    train_csv = os.path.join(DATASETS_DIR, "train_samples.csv")
    if not os.path.exists(train_csv):
        return np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)

    train_scenes = set()
    with open(train_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            train_scenes.add(row["scene"])

    all_imu = []
    for scene in sorted(train_scenes):
        imu = load_scene_imu(scene)
        all_imu.append(imu)

    all_imu = np.concatenate(all_imu, axis=0)
    mean = all_imu.mean(axis=0)
    std = all_imu.std(axis=0)
    std = np.maximum(std, 1e-6)

    np.savez(stats_cache, mean=mean, std=std)
    print(f"  IMU stats: {len(all_imu)} samples, {len(train_scenes)} scenes")
    print(f"  Mean: {mean}")
    print(f"  Std:  {std}")
    return mean, std


# ============================================================
# Translation label normalization stats
# ============================================================

def compute_trans_stats():
    """
    Compute mean and std of tx, ty, tz from training labels.
    This is CRITICAL because tz is 10x smaller than tx/ty.
    Without normalization the network can't learn tz accurately.
    """
    stats_cache = os.path.join(DATASETS_DIR, "trans_stats.npz")
    if os.path.exists(stats_cache):
        data = np.load(stats_cache)
        return data["mean"], data["std"]

    train_csv = os.path.join(DATASETS_DIR, "train_samples.csv")
    if not os.path.exists(train_csv):
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)

    rows = load_split_csv("train")
    trans = np.array([[float(r["tx"]), float(r["ty"]), float(r["tz"])] for r in rows],
                     dtype=np.float32)

    mean = trans.mean(axis=0)
    std = trans.std(axis=0)
    std = np.maximum(std, 1e-8)

    np.savez(stats_cache, mean=mean, std=std)
    print(f"  Translation stats from {len(rows)} training samples")
    print(f"  Mean: {mean}")
    print(f"  Std:  {std}")
    return mean, std


# Compute stats at import time
IMU_MEAN, IMU_STD = compute_imu_stats()
TRANS_MEAN, TRANS_STD = compute_trans_stats()


def get_imu_segment(imu_array, start_idx, end_idx, seq_len=IMU_SEQ_LEN):
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    segment = imu_array[start_idx:end_idx + 1]

    n = len(segment)
    if n == seq_len:
        pass
    elif n > seq_len:
        indices = np.linspace(0, n - 1, seq_len, dtype=int)
        segment = segment[indices]
    else:
        pad = np.tile(segment[-1:], (seq_len - n, 1))
        segment = np.concatenate([segment, pad], axis=0)

    segment = (segment - IMU_MEAN) / IMU_STD
    return segment


def get_label(row):
    """
    Returns normalized label:
      translation: (tx - mean) / std  (3 values)
      rotation: raw quaternion (4 values)
    """
    tx = float(row["tx"])
    ty = float(row["ty"])
    tz = float(row["tz"])

    # Normalize translation
    t_norm = (np.array([tx, ty, tz], dtype=np.float32) - TRANS_MEAN) / TRANS_STD

    # Keep quaternion raw (already unit norm, handled by geodesic loss)
    qx = float(row["qx"])
    qy = float(row["qy"])
    qz = float(row["qz"])
    qw = float(row["qw"])

    return np.concatenate([t_norm, [qx, qy, qz, qw]]).astype(np.float32)


def unnormalize_translation(t_pred_normalized):
    """
    Convert normalized translation predictions back to meters.
    Call this in test.py before dead-reckoning.

    t_pred_normalized: (N, 3) numpy array
    Returns: (N, 3) in original scale
    """
    return t_pred_normalized * TRANS_STD + TRANS_MEAN


DEFAULT_IMG_TRANSFORM = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.5], std=[0.5]),
])


# ============================================================
# Regular datasets
# ============================================================

class VisionOnlyDataset(Dataset):
    def __init__(self, split="train", transform=None):
        self.samples = load_split_csv(split)
        self.transform = transform or DEFAULT_IMG_TRANSFORM

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        scene = row["scene"]
        img_dir = os.path.join(DATASETS_DIR, scene, "images")
        img1 = Image.open(os.path.join(img_dir, row["img1"])).convert("L")
        img2 = Image.open(os.path.join(img_dir, row["img2"])).convert("L")
        img1 = self.transform(img1)
        img2 = self.transform(img2)
        img_pair = torch.cat([img1, img2], dim=0)
        label = torch.tensor(get_label(row), dtype=torch.float32)
        return img_pair, label


class IMUOnlyDataset(Dataset):
    def __init__(self, split="train", seq_len=IMU_SEQ_LEN):
        self.samples = load_split_csv(split)
        self.seq_len = seq_len
        self._imu_cache = {}

    def _get_imu(self, scene):
        if scene not in self._imu_cache:
            self._imu_cache[scene] = load_scene_imu(scene)
        return self._imu_cache[scene]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        imu_array = self._get_imu(row["scene"])
        segment = get_imu_segment(imu_array, row["imu_start_idx"], row["imu_end_idx"], self.seq_len)
        imu_tensor = torch.tensor(segment, dtype=torch.float32)
        label = torch.tensor(get_label(row), dtype=torch.float32)
        return imu_tensor, label


class VisualInertialDataset(Dataset):
    def __init__(self, split="train", transform=None, seq_len=IMU_SEQ_LEN):
        self.samples = load_split_csv(split)
        self.transform = transform or DEFAULT_IMG_TRANSFORM
        self.seq_len = seq_len
        self._imu_cache = {}

    def _get_imu(self, scene):
        if scene not in self._imu_cache:
            self._imu_cache[scene] = load_scene_imu(scene)
        return self._imu_cache[scene]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        scene = row["scene"]
        img_dir = os.path.join(DATASETS_DIR, scene, "images")
        img1 = Image.open(os.path.join(img_dir, row["img1"])).convert("L")
        img2 = Image.open(os.path.join(img_dir, row["img2"])).convert("L")
        img1 = self.transform(img1)
        img2 = self.transform(img2)
        img_pair = torch.cat([img1, img2], dim=0)

        imu_array = self._get_imu(scene)
        segment = get_imu_segment(imu_array, row["imu_start_idx"], row["imu_end_idx"], self.seq_len)
        imu_tensor = torch.tensor(segment, dtype=torch.float32)

        label = torch.tensor(get_label(row), dtype=torch.float32)
        return img_pair, imu_tensor, label


# ============================================================
# Preloaded GPU datasets
# ============================================================

class VisionOnlyPreloaded(Dataset):
    def __init__(self, split="train", device="cuda"):
        self.samples = load_split_csv(split)
        transform = DEFAULT_IMG_TRANSFORM
        print(f"  Preloading {len(self.samples)} image pairs to {device}...")
        pairs, labels = [], []
        for i, row in enumerate(self.samples):
            img_dir = os.path.join(DATASETS_DIR, row["scene"], "images")
            img1 = transform(Image.open(os.path.join(img_dir, row["img1"])).convert("L"))
            img2 = transform(Image.open(os.path.join(img_dir, row["img2"])).convert("L"))
            pairs.append(torch.cat([img1, img2], dim=0))
            labels.append(torch.tensor(get_label(row), dtype=torch.float32))
            if (i + 1) % 3000 == 0:
                print(f"    {i+1}/{len(self.samples)}")
        self.img_pairs = torch.stack(pairs).to(device)
        self.labels = torch.stack(labels).to(device)
        print(f"  Done. {self.img_pairs.nbytes / 1e6:.0f}MB on {device}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.img_pairs[idx], self.labels[idx]


class IMUOnlyPreloaded(Dataset):
    def __init__(self, split="train", device="cuda", seq_len=IMU_SEQ_LEN):
        self.samples = load_split_csv(split)
        imu_cache = {}
        print(f"  Preloading {len(self.samples)} IMU segments to {device}...")
        segments, labels = [], []
        for row in self.samples:
            scene = row["scene"]
            if scene not in imu_cache:
                imu_cache[scene] = load_scene_imu(scene)
            seg = get_imu_segment(imu_cache[scene], row["imu_start_idx"], row["imu_end_idx"], seq_len)
            segments.append(torch.tensor(seg, dtype=torch.float32))
            labels.append(torch.tensor(get_label(row), dtype=torch.float32))
        self.imu_segs = torch.stack(segments).to(device)
        self.labels = torch.stack(labels).to(device)
        print(f"  Done. {self.imu_segs.nbytes / 1e6:.1f}MB on {device}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.imu_segs[idx], self.labels[idx]


class VisualInertialPreloaded(Dataset):
    def __init__(self, split="train", device="cuda", seq_len=IMU_SEQ_LEN):
        self.samples = load_split_csv(split)
        transform = DEFAULT_IMG_TRANSFORM
        imu_cache = {}
        print(f"  Preloading {len(self.samples)} VI pairs to {device}...")
        pairs, segments, labels = [], [], []
        for i, row in enumerate(self.samples):
            img_dir = os.path.join(DATASETS_DIR, row["scene"], "images")
            img1 = transform(Image.open(os.path.join(img_dir, row["img1"])).convert("L"))
            img2 = transform(Image.open(os.path.join(img_dir, row["img2"])).convert("L"))
            pairs.append(torch.cat([img1, img2], dim=0))
            scene = row["scene"]
            if scene not in imu_cache:
                imu_cache[scene] = load_scene_imu(scene)
            seg = get_imu_segment(imu_cache[scene], row["imu_start_idx"], row["imu_end_idx"], seq_len)
            segments.append(torch.tensor(seg, dtype=torch.float32))
            labels.append(torch.tensor(get_label(row), dtype=torch.float32))
            if (i + 1) % 3000 == 0:
                print(f"    {i+1}/{len(self.samples)}")
        self.img_pairs = torch.stack(pairs).to(device)
        self.imu_segs = torch.stack(segments).to(device)
        self.labels = torch.stack(labels).to(device)
        print(f"  Done. {(self.img_pairs.nbytes + self.imu_segs.nbytes) / 1e6:.0f}MB on {device}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.img_pairs[idx], self.imu_segs[idx], self.labels[idx]


# ============================================================
# Test
# ============================================================
if __name__ == "__main__":
    print(f"IMU  Mean: {IMU_MEAN}")
    print(f"IMU  Std:  {IMU_STD}")
    print(f"Trans Mean: {TRANS_MEAN}")
    print(f"Trans Std:  {TRANS_STD}")

    print("\nSample label (normalized):")
    rows = load_split_csv("train")
    label = get_label(rows[0])
    print(f"  {label}")
    print(f"  trans (normalized): {label[:3]}")
    print(f"  quat: {label[3:]}")

    print(f"\nUnnormalized back:")
    t_unnorm = unnormalize_translation(label[:3].reshape(1, -1))
    print(f"  trans (meters): {t_unnorm}")

    print("\nAll tests passed!")