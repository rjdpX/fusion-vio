# Phase 2: Deep Visual-Inertial Odometry

## Project Overview

This project trains three neural networks to predict relative pose (position + orientation change) between consecutive frames from a simulated drone flying over textured ground planes in Blender:

1. **Vision-Only** — two consecutive downward-facing camera images
2. **IMU-Only** — inertial measurement unit readings between frames
3. **Visual-Inertial (VI)** — fused image pairs + IMU data

Per-step predictions are chained via dead-reckoning to reconstruct full trajectories, evaluated against ground truth using ATE RMSE (Absolute Trajectory Error, Root Mean Square Error).

**Final Results (Test Set — Completely Unseen Trajectories):**

| Model | ATE RMSE | Per-Sample Trans RMSE |
|-------|----------|----------------------|
| Vision | 4.71 m | 0.027 m |
| IMU | 2.73 m | 0.019 m |
| **Visual-Inertial** | **1.94 m** | **0.017 m** |

---

## Directory Structure

```
Phase2/
├── data_generation/
│   ├── generate_trajectory.py       # 13 parametric trajectory shapes
│   ├── generate_all_scenes.py       # Batch generation for all 20 scenes
│   ├── render_full_sequence.py      # Blender rendering script
│   ├── compute_imu.py               # Synthetic IMU from pose derivatives
│   ├── build_samples.py             # Training pairs from poses/images/IMU
│   ├── precompute_rotation.py       # Gyro integration → precomputed rotation
│   ├── process_all_scenes.py        # Batch IMU + samples for all scenes
│   ├── verify_dataset.py            # Dataset integrity checker
│   └── trajectory_plot.py           # Trajectory visualization
├── datasets/
│   ├── scene_001_circle/ ... scene_020_picasso/
│   │   ├── poses.csv                # 10,000 poses at 100Hz
│   │   ├── imu.csv                  # 10,000 IMU readings
│   │   ├── samples.csv              # 999 training pairs + gyro_quat columns
│   │   └── images/                  # 1,000 rendered frames (320×320 PNG)
│   ├── train_samples.csv            # 13,986 samples (14 scenes)
│   ├── val_samples.csv              # 1,998 samples (2 scenes)
│   ├── test_samples.csv             # 3,996 samples (4 scenes)
│   └── imu_stats.npz                # Cached IMU normalization statistics
├── training/
│   ├── networks.py                  # Network architectures (Vision/IMU/VI)
│   ├── dataloaders.py               # PyTorch datasets + GPU preloading
│   ├── train.py                     # Training loop
│   ├── test.py                      # Evaluation + dead-reckoning + plots
│   ├── split_dataset.py             # Train/val/test split by scene
│   ├── verify_imu_integration.py    # IMU accuracy verification
│   └── diagnose_labels.py           # Label statistics tool
├── models/
│   ├── vision_best.pth
│   ├── imu_best.pth
│   └── visual_inertial_best.pth
└── evaluation/
    └── run_YYYYMMDD_HHMMSS/         # Timestamped results
        ├── *_trajectory.png         # Per-scene trajectory plots
        ├── *_error_drift.png        # Per-scene ATE drift plots
        ├── *_results.csv            # Per-scene metrics
        └── comparison.csv           # Cross-model comparison
```

---

## Complete Pipeline

### Step 1: Trajectory Generation

```bash
cd Phase2/data_generation
python generate_all_scenes.py
```

Generates 20 scenes (10 per texture) using 13 parametric trajectory shapes inspired by the Blackbird UAV dataset. Each trajectory is 100 seconds at 100Hz = 10,000 poses.

**13 Trajectory Shapes:**

| Family | Shapes | Description |
|--------|--------|-------------|
| Simple closed | circle, oval, dice | Smooth constant-curvature |
| Crossing | figure8 | Self-intersecting, direction reversals |
| Radial 3/4/5-lobe | clover, star, patrick | Petal-like patterns |
| Loopy epicycloid | halfmoon, mouse, diamond, trefoil | Offset loops |
| Complex multi-harmonic | sid, picasso | Irregular paths |

Near-duplicates were identified and removed: thrice ≈ clover, ampersand ≈ mouse, winter ≈ star.

**Parameters:** height=6m, z_variation=±0.3m, scale=3m, look_ahead=2.0m (camera tilt).

### Step 2: Blender Rendering

```bash
# For each scene (using either data.blend or texture2.blend):
blender -b /path/to/data.blend -P render_full_sequence.py -- \
    --scene_name scene_001_circle --image_stride 10
```

- EEVEE renderer for speed
- 320×320 PNG, every 10th pose rendered → 1,000 images per scene
- Two ground textures: kids' play mat (texture 1) and isometric city (texture 2)
- Camera tilted ~18° forward via `--look_ahead 2.0` for Z observability

### Step 3: IMU Generation

```bash
python process_all_scenes.py
```

Runs `compute_imu.py` and `build_samples.py` for each scene.

**IMU computation:** Synthetic IMU from pose trajectory by finite differencing:
- Angular velocity: from rotation matrix differences between consecutive poses
- Linear acceleration: double-differencing position, then subtracting gravity
- Expressed in body frame: `a_body = R_world_to_body @ (a_world - gravity)`
- No noise added (ADD_NOISE = False)

**Sample construction:** Each sample contains:
- Image pair: consecutive rendered frames k and k+1
- IMU segment: 10 IMU readings between the two frames (indices from imu.csv)
- Label: relative pose `T_rel = T_k^(-1) @ T_{k+1}` expressed in frame k's body/local coordinate system

### Step 4: Precompute Rotation from Gyroscope

```bash
python precompute_rotation.py
```

This is a critical optimization. Since the gyroscope data is noise-free (synthetic), integrating angular velocity over each 10-step window recovers the EXACT relative rotation between frames. Verified error: 0.000004° over 10,000 steps.

This script adds four columns to each scene's `samples.csv`: `gyro_qx, gyro_qy, gyro_qz, gyro_qw`.

**Why this matters:** Instead of the network predicting 7D `[tx,ty,tz,qx,qy,qz,qw]`, IMU and VI networks now only predict 3D `[tx,ty,tz]`. Rotation comes for free from physics. This eliminated all rotation-related training instability and improved test ATE by 43%.

### Step 5: Dataset Split

```bash
cd Phase2/training
python split_dataset.py
```

Split by **whole scene** (not random samples) to ensure test trajectories are completely unseen:

| Split | Scenes | Shapes | Samples |
|-------|--------|--------|---------|
| Train | 14 (7 per texture) | circle, oval, diamond, figure8, star, clover, mouse | 13,986 |
| Val | 2 (1 per texture) | halfmoon | 1,998 |
| Test | 4 (2 per texture) | sid, picasso (never seen during training) | 3,996 |

### Step 6: Training

```bash
# Delete old models and caches when changing architecture
rm -f ../models/*.pth ../datasets/imu_stats.npz

# Vision: predicts full 7D (translation + rotation)
python train.py --mode vision --epochs 200 --alpha 70 --beta 50

# IMU: predicts 3D translation only (rotation from gyro)
python train.py --mode imu --epochs 200 --alpha 70

# Visual-Inertial: predicts 3D translation only (rotation from gyro)
python train.py --mode visual_inertial --epochs 200 --alpha 70
```

### Step 7: Evaluation

```bash
# Test set only
python test.py --all

# All splits with trajectory plots (for report figures)
python test.py --all --splits train val test
```

---

## Network Architecture

### VisionNet (~2.9M params) — Predicts 7D

```
MultiScaleVisionEncoder (3 parallel CNN streams):
  Stream 1: Conv(2→32, stride=2) → ResConvBlock → Pool(4×4) → 512-d
  Stream 2: Conv(2→64, stride=4) → ResConvBlock → Pool(4×4) → 1024-d
  Stream 3: Conv(2→128, stride=8) → ResConvBlock → Pool(4×4) → 2048-d
  Concat [3584] → FC → 512-d

PoseDecoder (separate heads):
  TransHead: 512 → 256 → 128 → 3  (tx, ty, tz)
  RotHead:   512 → 256 → 128 → 4  (qx, qy, qz, qw, normalized)
```

Vision-only still predicts rotation since it has no IMU access.

### IMUNet (~172K params) — Predicts 3D Translation Only

```
TemporalAttentionIMUEncoder:
  2-layer BiLSTM(6→64 per direction) → all timesteps (B, T, 128)
  Temporal attention: linear(128→1) → softmax → weighted sum → 128-d
  FC → 128-d

TranslationOnlyDecoder:
  128 → 64 → 32 → 3  (tx, ty, tz)
```

Rotation is precomputed from gyro integration. Not predicted.

### VisualInertialNet (~3.1M params) — Predicts 3D Translation Only

```
VisionEncoder → 512-d
IMUEncoder → 128-d, concatenated with gyro_quat (4-d) → 132-d

FusionGate:
  v_proj: 512 → 256
  i_proj: 132 → 256
  gate = sigmoid(Linear(concat(v,i), 256))
  fused = gate * v + (1-gate) * i → 256-d

TranslationOnlyDecoder:
  256 → 128 → 64 → 3  (tx, ty, tz)
```

The precomputed gyro quaternion is fed as additional input to the IMU branch, so the fusion network knows the current rotation state when predicting translation.

---

## Loss Function

### Vision: Full Pose Loss
```
L_trans = wx*(Δtx)² + wy*(Δty)² + wz*(Δtz)²   where wx=wy=1.0, wz=4.0
L_rot = mean(1 - |q_pred · q_gt|)               quaternion geodesic distance
L_total = alpha * L_trans + beta * L_rot         alpha=70, beta=50
```

### IMU / Visual-Inertial: Translation-Only Loss
```
L_trans = wx*(Δtx)² + wy*(Δty)² + wz*(Δtz)²   where wx=wy=1.0, wz=4.0
L_rollout = 5-step accumulated translation error with Z boost
L_total = alpha * L_trans + gamma * L_rollout    alpha=70, gamma=0.5
```

No rotation loss at all for IMU/VI — rotation is perfect from gyro.

**Why wz=4.0:** tz has standard deviation ~0.008m vs tx/ty ~0.018m (2.5× smaller). Without per-axis weighting, tz gets 2.5× less gradient signal, causing systematic Z underprediction that compounds over 999 dead-reckoning steps.

**Why rollout loss:** Per-sample RMSE of 0.005m looks good, but systematic bias compounds over 999 steps into meters of trajectory error. The 5-step rollout penalty directly penalizes this accumulated bias.

---

## Training Configuration

- **Optimizer:** Adam, lr=1e-3, weight_decay=1e-4
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=7)
- **Early stopping:** patience=30 on validation loss
- **Batch size:** 64
- **Gradient clipping:** max_norm=0.5
- **GPU preloading:** All data loaded to GPU at init (~1.8GB for vision), epochs run in ~14s

---

## IMU Normalization

Channel-wise mean/std computed from training set only, cached to `imu_stats.npz`:
```
IMU_normalized = (IMU_raw - mean) / std
```

Gyroscope values ~0.001 rad/s vs accelerometer ~9.8 m/s² (gravity). Without normalization, the LSTM wastes capacity on scale differences.

IMU sequences are resampled from 10 raw readings to 20 via linear interpolation, giving the BiLSTM a denser temporal signal.

---

## Evaluation: Dead-Reckoning

1. Start from ground-truth first pose (position + orientation)
2. For each step:
   - **Translation:** predicted by the network → rotated to world frame: `p += R_current @ t_rel`
   - **Rotation:**
     - Vision: from network prediction (canonicalized: flip if qw < 0)
     - IMU/VI: from precomputed gyro quaternion (essentially perfect)
   - Update: `R_current = R_current @ R_rel`
3. Compare reconstructed trajectory to ground truth at all 1000 positions
4. **ATE RMSE** = sqrt(mean(position_errors²))

---

## IMU Integration Verification

A dedicated verification script (`verify_imu_integration.py`) confirmed data quality:

| Test | Result | Status |
|------|--------|--------|
| Double-integrating acceleration → position | 3mm error over 10,000 steps | PASS |
| Integrating gyroscope → rotation | 0.000004° error | PASS |
| Vision labels match direct pose computation | 0.0000000000m error | PASS |
| Per-window (10-step) IMU translation integration | 0.019m mean error | INFO |

The 0.019m per-window translation error from finite differencing is the theoretical floor for IMU-only translation prediction.

---

## Key Technical Decisions

### Camera Tilt (~18° from vertical)

A purely downward-facing camera cannot detect altitude changes — a 0.01m height change produces <1 pixel of scale change in a 320×320 image. By tilting the camera 18° forward (look_ahead=2.0m, arctan(2/6)=18.4°), vertical motion produces visible parallax. This stays within the project's ±45° limit.

### Precomputed Rotation (Most Impactful Change)

Instead of asking the network to learn rotation from data, we integrate the gyroscope directly. This:
- Eliminated rotation prediction entirely for IMU/VI networks
- Removed all rotation loss instability (beta warmup, sign flips, oscillation)
- Let the network focus 100% on translation accuracy
- **Improved test ATE from 3.40m → 1.94m (43% improvement)**

### Quaternion Canonicalization

The network consistently predicted qw ≈ -0.999 instead of +0.999. Since q and -q represent the same rotation, this is mathematically correct per-step. But during dead-reckoning, the sign flip accumulates. Fixed by flipping any prediction where qw < 0 before constructing the rotation matrix.

### Learned Gating Fusion

Instead of hard concatenation of vision and IMU features, a sigmoid gate decides per-sample how much to trust each modality:
```
gate = sigmoid(W @ [v_feat, i_feat])
fused = gate * v_proj + (1-gate) * i_proj
```
This allows the network to suppress the vision branch when texture is ambiguous and suppress IMU when dynamics are low.

---

## Results

### Per-Split Comparison

| Model | Train ATE | Val ATE | Test ATE |
|-------|-----------|---------|----------|
| Vision | 2.93 m | 2.87 m | 4.71 m |
| IMU | 1.24 m | 1.47 m | 2.73 m |
| **VI** | **0.58 m** | **1.64 m** | **1.94 m** |

### Per-Scene Test Results

| Model | scene_009_sid | scene_010_picasso | scene_019_sid | scene_020_picasso |
|-------|-------------|-------------------|-------------|-------------------|
| Vision | 4.37 m | 3.64 m | 5.19 m | 5.63 m |
| IMU | 2.93 m | 2.54 m | 2.93 m | 2.54 m |
| **VI** | **1.63 m** | **1.96 m** | **1.80 m** | **2.39 m** |

**Key observations:**
- VI consistently beats both unimodal models across all test scenes
- IMU results are identical across textures (expected — IMU doesn't see images)
- Vision degrades more on texture 2 (city scene has less distinctive local features)
- VI best-case is 1.63m on sid — the network learns meaningful sensor fusion

---

## Bugs Fixed

| Bug | Symptom | Fix |
|-----|---------|-----|
| Image naming mismatch | samples.csv referenced wrong filenames | `i // frame_step` for sequential naming |
| Blender argument parsing | Script couldn't read --scene_name | Filter sys.argv to args after `--` |
| Rotation evaluation broken | Rotation RMSE always 2.0 | Switched to geodesic `1-abs(dot)` metric |
| /tmp full during training | Multiprocessing temp files | Cleaned conda cache (21GB freed) |
| Vision stuck with 2 textures | Val loss flat at 0.0154 | Multi-scale 3-stream encoder |
| Quaternion sign flip | Dead-reckoning spiral | Canonicalize: flip if qw < 0 |
| Z drift (4-5m vertical) | Camera can't see altitude | Camera tilt + wz=4.0 + rollout loss |
| Corrupted images scene_012 | 34 broken PNGs | Re-rendered that scene |
| Rotation loss oscillation | Max errors up to 124° | Eliminated rotation prediction (precomputed from gyro) |
| split_dataset.py crash | Hardcoded fieldnames | Dynamic fieldnames from data |

---

## Post-Processing: Pose Graph Optimization

### Motivation

Dead-reckoning accumulates per-step prediction errors over 999 steps. Even with per-step RMSE of 0.017m, systematic drift compounds into 1.9m+ trajectory error. Dead-reckoning is fundamentally open-loop — each step's error carries forward permanently with no mechanism for correction.

### Approach

Instead of naive sequential composition, all 1,000 positions are jointly optimized using `scipy.optimize.least_squares` subject to three constraints:

1. **Relative constraints:** Each consecutive pair of positions should match the network's predicted translation (rotated to world frame): `pos[i+1] - pos[i] ≈ R[i] @ t_rel[i]`
2. **Loop closure:** The last position should equal the first: `pos[N] ≈ pos[0]` (all trajectories are closed loops). Weight: 2.0
3. **Smoothness prior:** Penalizes sudden jumps via second-derivative regularization: `pos[i+1] - 2*pos[i] + pos[i-1] ≈ 0`. Weight: 0.05

The optimizer finds the trajectory that best satisfies all three rules simultaneously. The network predictions are still respected — they just get nudged slightly so the global trajectory is consistent.

### How It Works

1. Run network predictions normally (same as dead-reckoning)
2. Build initial trajectory via dead-reckoning (used as starting guess)
3. Compute world-frame translations from predictions using the dead-reckoned rotations
4. Solve the least-squares optimization with the three constraint types
5. The optimized trajectory distributes drift evenly across the whole path instead of accumulating it at the end

### Key Insight

The loop closure constraint is the critical differentiator. It "knows" the trajectory should close, which distributes the accumulated drift evenly across the entire trajectory. Without loop closure, optimization barely helps — relative constraints alone just reproduce dead-reckoning with minor smoothing.

### Limitation

This approach exploits the specific property that all evaluation trajectories are closed loops. For open trajectories, the loop closure constraint would be incorrect and would warp the trajectory. A more general approach would require visual place recognition or sliding-window optimization.

### Results: Dead-Reckoning vs Optimized (Test Set)

| Model | DR ATE | Optimized ATE | Improvement |
|-------|--------|---------------|-------------|
| Vision | 4.71 m | 3.47 m | 26% |
| IMU | 2.73 m | 1.84 m | 33% |
| **VI** | **1.94 m** | **1.18 m** | **39%** |

*Note: Results may vary slightly between runs due to optimizer convergence.*

### Results: Dead-Reckoning vs Optimized (Validation Set)

| Model | DR ATE | Optimized ATE | Improvement |
|-------|--------|---------------|-------------|
| Vision | 2.87 m | 1.89 m | 34% |
| IMU | 1.47 m | 0.96 m | 35% |
| **VI** | **1.64 m** | **0.94 m** | **43%** |

### Running the Optimization

```bash
cd Phase2/training

# Test set only
python test_full_stack_vio.py --all --splits test

# Val and test
python test_full_stack_vio.py --all --splits val test
```

**Warning:** Do not run on the train split (14 scenes × 3 models = 42 optimizer calls with 2,997 variables each). This will exhaust system memory. The optimizer uses multithreaded BLAS internally — if running on limited hardware, set thread limits:
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
```

---

## Hardware

- **GPU:** NVIDIA GeForce RTX 5060 (8GB VRAM)
- **Training time:** ~14s/epoch (vision/VI with GPU preloading), ~0.7s/epoch (IMU)
- **Conda environment:** `vio_phase2`, Python 3.10, PyTorch with CUDA

---

## References

- **Blackbird Dataset** (Antonini et al., 2018) — trajectory design, sensor configuration
- **PRGFlow** (Sanket et al., 2020) — multi-scale encoder, decoupled heads, loss design
- **IC-STN** (Lin & Lucey, 2017) — iterative spatial transformer framework