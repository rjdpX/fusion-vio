# Phase 2: Visual-Inertial Odometry — Development Log

## Project Overview

This phase implements a deep learning pipeline for visual-inertial odometry (VIO). A simulated drone flies over textured ground planes in Blender, and three neural networks are trained to predict relative pose from:

1. **Vision Only** — two consecutive downward-facing camera images
2. **IMU Only** — inertial measurement unit readings between frames
3. **Visual-Inertial** — both image pairs and IMU data fused together

The output is a 7D relative pose: `[tx, ty, tz, qx, qy, qz, qw]` (translation + unit quaternion). These per-step predictions are chained via dead-reckoning to reconstruct full trajectories, which are evaluated against ground truth using ATE RMSE (Absolute Trajectory Error).

---

## Directory Structure

```
Phase2/
├── data_generation/
│   ├── generate_trajectory.py    # Parametric trajectory generator (13 shapes)
│   ├── generate_all_scenes.py    # Batch generation for all scenes
│   ├── compute_imu.py            # Synthetic IMU from pose derivatives
│   ├── build_samples.py          # Creates training pairs from poses/images/IMU
│   ├── render_full_sequence.py   # Blender rendering script
│   ├── process_all_scenes.py     # Batch IMU + samples for all scenes
│   ├── verify_dataset.py         # Dataset integrity checker
│   └── trajectory_plot.py        # Trajectory visualization
├── datasets/
│   ├── scene_001_circle/         # Each scene has: poses.csv, imu.csv,
│   ├── scene_002_oval/           #   samples.csv, images/
│   ├── ...                       
│   ├── scene_020_picasso/        # 20 scenes total (2 textures × 10 trajectories)
│   ├── train_samples.csv         # Combined training metadata
│   ├── val_samples.csv           # Combined validation metadata
│   ├── test_samples.csv          # Combined test metadata
│   ├── imu_stats.npz             # Cached IMU normalization stats
│   └── trans_stats.npz           # Cached translation normalization stats
├── training/
│   ├── networks.py               # Network architectures
│   ├── dataloaders.py            # PyTorch datasets (regular + GPU-preloaded)
│   ├── train.py                  # Training loop with decoupled loss
│   ├── test.py                   # Evaluation, dead-reckoning, plotting
│   ├── split_dataset.py          # Train/val/test split by scene
│   └── diagnose_labels.py        # Label statistics diagnostic tool
├── models/
│   ├── vision_best.pth           # Best saved model weights
│   ├── imu_best.pth
│   └── visual_inertial_best.pth
└── evaluation/
    └── run_YYYYMMDD_HHMMSS/      # Timestamped evaluation outputs
        ├── vision_scene_*_trajectory.png
        ├── *_error_drift.png
        ├── *_results.csv
        ├── comparison.csv
        └── comparison_bar.png
```

---

## Dataset Generation Pipeline

### Step 1: Trajectory Generation

Parametric equations generate smooth closed-loop trajectories inspired by the Blackbird UAV dataset. The Blackbird paper used waypoint-based minimum-snap optimization; we approximate those shapes with parametric curves.

**13 unique trajectory shapes** organized by family to maximize diversity:

| Family | Shapes | Purpose |
|--------|--------|---------|
| Simple closed | circle, oval, dice | Smooth constant-curvature motion |
| Crossing | figure8 | Self-intersecting, direction reversals |
| Radial (3/4/5 lobes) | clover, star, patrick | Petal-like motion patterns |
| Loopy | halfmoon, mouse, diamond, trefoil | Epicycloid curves, offset loops |
| Complex | sid, picasso | Irregular multi-harmonic paths |

Near-duplicate shapes were identified and removed (thrice≈clover, ampersand≈mouse, winter≈star).

**Parameters:** 100Hz sampling rate, 100 seconds duration per scene, height ~6m with ±0.3m variation, scale 3m.

### Step 2: Blender Rendering

- Large textured ground plane with downward-facing camera
- Two textures used: kids' play mat (texture 1) and isometric city scene (texture 2)
- 320×320 PNG renders, every 10th pose rendered (stride 10)
- 1000 images per scene, 10,000 IMU samples per scene
- EEVEE renderer for speed

### Step 3: IMU Generation

Synthetic IMU computed from pose trajectory by finite differencing:
- Angular velocity from orientation differences
- Linear acceleration from double-differentiating position
- Gravity added in sensor frame
- Small Gaussian noise added
- Zero initial bias assumed (per project spec)

### Step 4: Training Pair Construction

Each sample contains:
- Image pair: `image_k` and `image_{k+1}` (consecutive rendered frames)
- IMU segment: all 10 IMU readings between the two frames
- Label: relative pose `T_rel = T_k^{-1} @ T_{k+1}` (in local/body frame)

**Critical detail:** Translation labels are in frame-1's local coordinate system, not world frame. This matches the dead-reckoning assumption in evaluation.

### Step 5: Dataset Split

Split by **whole scene** (not random frame pairs) to ensure test trajectories are completely unseen.

| Split | Scenes | Samples |
|-------|--------|---------|
| Train | 14 scenes (7 per texture): circle, oval, diamond, figure8, star, clover, mouse | 13,986 |
| Val | 2 scenes: halfmoon (both textures) | 1,998 |
| Test | 4 scenes: sid, picasso (both textures) | 3,996 |

---

## Network Architecture Evolution

### Version 1: Small Plain CNN (28K params)

```
VisionNet:  Conv(2→16) → Conv(16→32) → Conv(32→64) → AvgPool(1) → FC → 7D
IMUNet:     LSTM(6→32, 1 layer) → FC → 7D
VI:         CNN(→64) + LSTM(→16) → concat(48) → FC → 7D
```

**Problem:** Too small to handle two textures. Got stuck at constant val loss with multi-texture data. Single output head for all 7D values caused translation/rotation interference.

### Version 2: Separate Translation/Rotation Heads (28K params)

Same backbone but split into:
- Translation head: backbone → FC → 3D `(tx, ty, tz)`
- Rotation head: backbone → FC → 4D `(qx, qy, qz, qw)` with `F.normalize`

**Improvement:** Rotation learned instantly, translation improved. But still too small for multi-texture.

### Version 3: ResNet-style with Residual Blocks

Added skip connections: `output = F(x) + x` to prevent vanishing gradients.
- ConvResBlock for vision (2D residual blocks)
- FCResBlock for IMU (1D residual blocks)
- Separate heads maintained

**Result:** Better gradient flow but similar capacity limitations.

### Version 4 (Current): Encoder-Decoder with Multi-Scale Features (~1.1M params)

```
VisionEncoder (multi-scale):
  Scale 1: Conv 2→32, stride 2  [64×64] → pool to 4×4 → 512-d
  Scale 2: Conv 32→64, stride 2 [32×32] → pool to 4×4 → 1024-d
  Scale 3: Conv 64→128, stride 2 [16×16] → pool to 4×4 → 2048-d
  Concat [3584] → FC → 256-d feature

IMUEncoder (attention):
  2-layer LSTM(6→64) over all timesteps
  Learned temporal attention weights
  Weighted sum → FC → 128-d feature

PoseDecoder (per head):
  feat → feat/2 → feat/4 → 3D (translation)
  feat → feat/2 → feat/4 → 4D (rotation, normalized)

VisualInertialNet:
  Vision(256-d) + IMU(128-d) → concat(384) → FC(256) → PoseDecoder
```

**Key design decisions:**
- Multi-scale features preserve spatial motion information instead of collapsing to 1×1
- Temporal attention lets IMU branch focus on informative timesteps
- Deeper decoder heads (3 layers each) for better feature-to-pose mapping
- ~1M params is appropriate for ~14K training samples

---

## Loss Function Evolution

### Version 1: Weighted MSE
```
L = alpha * MSE(t_pred, t_gt) + beta * MSE(q_pred, q_gt)
```
**Problem:** MSE on quaternion components doesn't handle q/-q ambiguity (q and -q represent the same rotation). Also, translation and rotation have wildly different scales.

### Version 2 (Current): Decoupled Loss with Geodesic Rotation

```
L_trans = MSE(t_pred, t_gt)
L_rot   = mean(1 - |q_pred · q_gt|)
L_total = alpha * L_trans + beta * L_rot
```

The quaternion dot-product loss measures actual angular distance on SO(3) and correctly handles the sign ambiguity. Training logs show separate T_loss and R_loss columns.

**Weight tuning history:**
| alpha | beta | Result |
|-------|------|--------|
| 1.0 | 100.0 | Network focused on rotation, ignored translation |
| 100.0 | 1.0 | Network focused on translation, rotation RMSE = 2.0 (broken) |
| 1.0 | 1.0 | Rotation converged too fast, total loss too small for gradients |
| 70 | 30 | Best balance found empirically |

---

## Data Normalization

### IMU Normalization (Added in v5)

**Problem:** Gyroscope values ~0.001 rad/s while accelerometer ~9.8 m/s² (gravity). LSTM wastes capacity on scale differences.

**Fix:** Channel-wise normalization `(x - mean) / std` computed from training set only, cached to `imu_stats.npz`.

### Translation Label Normalization (Added in v7)

**Problem:** Labels are tiny — tx/ty std ~0.018m, tz std ~0.008m. The network predicts near-zero for everything. Even tiny tz bias accumulates over 999 dead-reckoning steps into meters of Z drift.

**Fix:** Normalize translation labels `(t - mean) / std` from training set, cached to `trans_stats.npz`. Predictions unnormalized back to meters in `test.py` before dead-reckoning.

---

## Training Configuration

- **Optimizer:** Adam, lr=1e-3, weight_decay=1e-4
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=7)
- **Early stopping:** patience=20 on validation loss
- **Batch size:** 64
- **Gradient clipping:** max_norm=1.0
- **GPU preloading:** All data loaded to GPU at init (~1.8GB), epochs run in ~2s instead of ~50s

---

## Evaluation Pipeline

### Per-Sample Metrics
- **Translation RMSE:** L2 distance between predicted and GT relative translation (in meters)
- **Rotation Error:** Geodesic angular distance `2 * arccos(|q_pred · q_gt|)` in degrees

### Trajectory Metrics (Dead-Reckoning)
1. Start from ground-truth first pose
2. For each step: `t_world = R_current @ t_rel`, then `pos += t_world`, `R = R @ R_rel`
3. Compare reconstructed trajectory to ground truth
4. **ATE RMSE:** Root mean square of position errors at all timesteps

### Outputs per evaluation run (timestamped, non-overwriting):
- Per-scene trajectory plots (top view, side view, 3D view)
- Per-scene error drift plots (ATE over time)
- Results CSV with all metrics
- Comparison bar chart across all three models

---

## Key Bugs Fixed

| Bug | Symptom | Fix |
|-----|---------|-----|
| Image naming mismatch | `samples.csv` referenced `image_000010.png` but disk had `image_000001.png` | Changed `build_samples.py` to use `i // frame_step` for image naming |
| Blender argument parsing | Script couldn't read `--scene_name` | Filter `sys.argv` to only args after `--` separator |
| Typo folder | `scene_001_cricle` had images but no CSVs | Deleted stale directory |
| Rotation evaluation broken | `Rotation RMSE: 1.999999` for every model | Changed from L2 quaternion distance to geodesic `1 - abs(dot)` which handles q/-q |
| `/tmp` full | Multiprocessing temp files filled disk | Cleaned conda cache (freed 21GB), set `num_workers=0` |
| Vision stuck with 2 textures | Val loss flat at 0.0154, network couldn't learn | Increased CNN capacity from 16→32→64 to 32→64→128 with multi-scale features |
| Systematic Z drift | Predicted trajectory drops 4-5m below GT | Added translation label normalization so tz (std=0.008) gets equal weight as tx (std=0.018) |

---

## Results Summary (Latest Run)

### Per-Sample Accuracy
| Model | Trans RMSE (m) | Trans Mean (m) | Rot Mean (deg) |
|-------|---------------|-----------------|-----------------|
| Vision | 0.0131 | 0.0101 | 0.11 |
| IMU | 0.0099 | 0.0076 | 0.21 |
| Visual-Inertial | 0.0075 | 0.0054 | 0.12 |

### Trajectory ATE RMSE (Dead-Reckoned)
| Model | ATE RMSE (m) |
|-------|-------------|
| Vision | 2.42 |
| IMU | 3.46 |
| Visual-Inertial | 2.88 |

**Note:** The gap between per-sample accuracy and trajectory ATE is due to dead-reckoning drift accumulation over 999 steps. This is expected behavior — even 0.01m per-step error compounds to ~2-3m over a full trajectory. Classical VIO systems use loop closure and optimization to correct this; our feedforward networks do not.

---

## How to Run Everything

### Generate Dataset
```bash
cd Phase2/data_generation
python generate_all_scenes.py

# Render each scene (slow — ~1hr per scene)
blender -b /path/to/data.blend -P render_full_sequence.py -- --scene_name scene_001_circle --image_stride 10
# ... repeat for all 20 scenes with both .blend files

python process_all_scenes.py   # computes IMU + builds samples
python verify_dataset.py       # checks everything
```

### Train
```bash
cd Phase2/training
rm -f ../datasets/imu_stats.npz ../datasets/trans_stats.npz
python split_dataset.py
python train.py --mode vision --epochs 150 --alpha 70 --beta 30
python train.py --mode imu --epochs 150 --alpha 70 --beta 30
python train.py --mode visual_inertial --epochs 150 --alpha 70 --beta 30
```

### Evaluate
```bash
python test.py --all
# Results saved to evaluation/run_YYYYMMDD_HHMMSS/
```

---

## References

- Blackbird Dataset (Antonini et al., 2018) — trajectory design inspiration
- PRGFlow (Sanket et al., 2020) — network architecture and loss function insights
- IC-STN (Lin & Lucey, 2017) — iterative spatial transformer framework
