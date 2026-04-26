# Phase 2: Deep Visual-Inertial Odometry

This repository implements the full Phase 2 pipeline for learning relative pose from:

- two RGB frames only (`vision`)
- IMU only (`imu`)
- two RGB frames plus the IMU window between them (`fusion`)

The project uses synthetic Blender data with a downward-looking camera over a textured plane, trains the three required baselines, and evaluates them by dead-reckoning the predicted relative motions into trajectories.

## Current Status

The codebase is functional end to end:

- Blender dataset generation is implemented.
- The PyTorch dataset loader is implemented.
- The three required model branches are implemented.
- Training and checkpointing are implemented.
- Evaluation with dead-reckoning, ATE, RTE, CSV outputs, and trajectory plots is implemented.
- Multiple curriculum runs have already been executed and compared.

Current best checkpoints:

- `vision`: `outputs/vision_stage15/best.pt`
- `fusion`: `outputs/fusion_stage15_geom/best.pt`

Current best test metrics:

| Model | Experiment | ATE RMSE (m) | RTE RMSE (m) |
| --- | --- | ---: | ---: |
| Vision only | `vision_stage15` | `0.170964` | `0.065070` |
| Vision + IMU | `fusion_stage15_geom` | `0.170489` | `0.063275` |
| IMU only | `imu_1500` | `0.827441` | `0.267613` |

Interpretation:

- The visual curriculum is now working.
- The fusion model improved with the same curriculum.
- Large jumps in trajectory difficulty still degrade both `vision` and `fusion`.
- The next useful work is controlled curriculum expansion, uncertainty calibration, and a filter-backed sanity check, not a larger GPU yet.

## Repository Layout

Core files:

- [scripts/blender_generate.py](scripts/blender_generate.py)
- [deepvio/data/dataset.py](deepvio/data/dataset.py)
- [deepvio/models/networks.py](deepvio/models/networks.py)
- [deepvio/losses.py](deepvio/losses.py)
- [deepvio/train.py](deepvio/train.py)
- [deepvio/evaluate.py](deepvio/evaluate.py)
- [configs/base.yaml](configs/base.yaml)
- [configs/imu.yaml](configs/imu.yaml)
- [configs/vision.yaml](configs/vision.yaml)
- [configs/fusion.yaml](configs/fusion.yaml)

Curriculum configs added during experimentation:

- `vision_1500_aug.yaml`
- `fusion_1500_aug.yaml`
- `vision_1500_easy_aug.yaml`
- `fusion_1500_easy_aug.yaml`
- `vision_stage1.yaml`
- `fusion_stage1.yaml`
- `imu_stage1.yaml`
- `vision_stage15.yaml`
- `fusion_stage15.yaml`
- `vision_stage2.yaml`
- `fusion_stage2.yaml`
- `vision_stage2lite.yaml`
- `fusion_stage2lite.yaml`
- `vision_stage16.yaml`
- `fusion_stage16.yaml`
- `vision_stage15_geom.yaml`
- `fusion_stage15_geom.yaml`

## Problem Setup

The task is to predict the relative pose between two camera frames:

- input:
  - image `I_t`
  - image `I_{t+1}`
  - all IMU samples between them
- output:
  - relative translation `Δt = [tx, ty, tz]`
  - relative rotation `ΔR` in SO(3) log-vector form `[rx, ry, rz]`

At evaluation time, these relative poses are chained by dead-reckoning to reconstruct a 3D trajectory.

## Data Generation

Synthetic data is generated in Blender using a downward-looking camera above a large plane with a randomly selected floor texture.

### Generated Files Per Sequence

Each sequence directory contains:

```text
images/
imu.csv
states.csv
pairs.csv
intrinsics.json
```

`pairs.csv` is the supervised training target file:

```text
frame_i,frame_j,imu_i,imu_j,tx,ty,tz,rx,ry,rz
```

### Synthetic World Assumptions

- Plane at `z = 0`
- Downward-facing monocular camera
- Fixed intrinsics
- No lens distortion
- No explicit motion blur or sim2real effects
- Textured floor chosen from `data/textures_selected/`

### IMU Model

The IMU is synthesized directly from the generated ground-truth trajectory:

- velocity from finite differences of position
- acceleration from second differences
- angular velocity from quaternion differences
- body-frame specific force after gravity compensation
- additive Gaussian noise

Current noise parameters in [scripts/blender_generate.py](scripts/blender_generate.py):

- accelerometer noise: `0.035`
- gyroscope noise: `0.002`

Bias is not explicitly estimated or modeled. That matches the simplified assumptions allowed by the course project.

### Effective Sensor Rates

Typical generation settings:

- `rate = 100`
- `camera_stride = 10`
- `duration = 2.0`

This means:

- IMU rate: `100 Hz`
- effective camera rate used for supervision: `10 Hz`
- about `21` rendered camera frames per 2-second sequence
- about `20` supervised pose pairs per sequence

## Dataset Layout And Distribution

Example dataset layout:

```text
data/synth_stage15/
  train/
    seq_0000/
    ...
  val/
  test/
```

For the main runs so far, the common split has been:

- `train:72`
- `val:20`
- `test:20`

That produces:

- `1440` training pairs
- `400` validation pairs
- `400` test pairs

Earlier baseline runs also used:

- `train:120`
- `val:20`
- `test:20`

which produced:

- `2400` training pairs
- `400` validation pairs
- `400` test pairs

## Model Architecture

Implemented in [deepvio/models/networks.py](deepvio/models/networks.py).

The baseline code uses compact learned encoders that are easier to train on the current synthetic dataset scale.

That baseline was later revised with a geometry-aware variant that adds:

- correlation-aware visual features
- planar-biased visual pose decomposition
- uncertainty prediction
- uncertainty-weighted fusion of visual and IMU pose priors

### High-Level Diagram

```mermaid
flowchart TD
    A0[Image t] --> A1[Shared ResNet-34 visual encoder]
    A2[Image t+1] --> A1
    A1 --> A3[Global pooled features]
    A3 --> A4[Concat p0, p1, p1-p0, |p1-p0|]
    A4 --> A5[Linear projection]

    B0[IMU window N x 6] --> B1[Linear 6 to hidden]
    B1 --> B2[2-layer BiLSTM]
    B2 --> B3[Attention pooling]
    B3 --> B4[Linear projection]

    A5 --> C0[Vision branch pose head]
    B4 --> C1[IMU branch pose head]

    A5 --> D0[2-token cross-modal attention]
    B4 --> D0
    D0 --> D1[Learned gate alpha]
    D1 --> D2[Fused embedding]
    D2 --> D3[Fusion pose head]
```

### Vision Branch

`VisionOnlyNet`:

- shared `ResNet-34` backbone
- remove final classifier
- adaptive average pooling
- build a motion feature from:
  - `p0`
  - `p1`
  - `p1 - p0`
  - `|p1 - p0|`
- project to hidden dimension
- predict 6-DoF pose with an MLP head

This design is simple but effective for paired-image motion estimation on a planar scene.

### Geometry-Aware Revision

The newer `*_geom` experiments use a revised internal architecture in [deepvio/models/networks.py](deepvio/models/networks.py):

- the visual encoder includes a feature-correlation block
- the visual branch decomposes pose into:
  - planar motion components
  - roll/pitch residuals
- the visual branch predicts uncertainty
- the IMU branch predicts:
  - pose prior
  - uncertainty
  - small bias-like residual
- the fusion branch performs uncertainty-weighted prior fusion and then predicts a residual correction

This revision is more geometry-aware than the original generic pooled-feature baseline.

### IMU Branch

`IMUOnlyNet`:

- linear layer from `6 -> hidden_dim`
- `2-layer` bidirectional LSTM
- attention pooling across the temporal dimension
- output projection
- MLP pose head

This branch is intended as the inertial-only baseline.

### Fusion Branch

`FusionNet`:

- same visual encoder as the vision branch
- same IMU encoder as the IMU branch
- stack the visual and inertial embeddings as two tokens
- apply `MultiheadAttention`
- split back into updated visual and inertial tokens
- compute a learned gate:
  - `alpha = sigmoid(g([v, i]))`
- form fused embedding:
  - `z = alpha * v + (1 - alpha) * i`
- predict 6-DoF pose with the same MLP-style pose head

This is a compact feature-level fusion design. It is not a classical filter or bundle-adjustment system.

### Architectural Notes

- hidden dimension: `256`
- pose head: `LayerNorm -> Linear -> GELU -> Dropout -> Linear -> GELU -> Dropout -> Linear(6)`
- fusion attention: `8` heads
- visual backbone can use pretrained `ResNet-34` weights

For the visual and fusion experiments on small data, pretrained visual weights were enabled because training the visual backbone from scratch was not reliable enough.

## Training

Implemented in [deepvio/train.py](deepvio/train.py).

Training features:

- CUDA
- AMP mixed precision
- TF32
- `torch.compile`
- `AdamW`
- cosine learning-rate schedule
- gradient clipping
- early stopping
- warm-start initialization from previous checkpoints

Warm-start loading now deserializes checkpoints on CPU before copying weights to GPU. This avoids unnecessary CUDA memory pressure during initialization.

Base config in [configs/base.yaml](configs/base.yaml):

```yaml
seed: 7
device: cuda
data:
  root: data/synth
  image_size: 224
  imu_window: 10
  num_workers: 8
  pin_memory: true
  persistent_workers: true
model:
  hidden_dim: 256
  dropout: 0.15
  pretrained_visual: false
training:
  epochs: 80
  batch_size: 96
  lr: 0.0003
  weight_decay: 0.0001
  grad_clip_norm: 5.0
  amp: true
  compile: true
  tf32: true
  val_every: 1
  early_stop_patience: 15
loss:
  trans_weight: 1.0
  rot_weight: 12.0
  consistency_weight: 0.05
```

### Loss

The training loss is a weighted translation and rotation regression loss:

- translation term
- rotation term
- optional consistency term from the config

The important practical balance has been:

- translation weight: `1.0`
- rotation weight: `12.0`

That weighting matters because raw translation and rotation magnitudes are on different scales.

## Evaluation

Implemented in [deepvio/evaluate.py](deepvio/evaluate.py).

Evaluation does the following:

1. run the model on the selected split
2. predict pairwise relative poses
3. dead-reckon them into a trajectory
4. build the ground-truth dead-reckoned trajectory
5. compute:
   - `ATE RMSE`
   - `RTE RMSE`
6. save:
   - `metrics.json`
   - `relative_predictions.csv`
   - `trajectory_3d.png`

Output example:

```text
outputs/fusion_stage15/eval_test/
  metrics.json
  relative_predictions.csv
  trajectory_3d.png
```

## Environment

The conda environment is:

```bash
conda activate deepvio
```

Check CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## How To Run

### 1. Curate textures

Use:

```text
data/textures_selected/
```

These are realistic floor and ground textures. Weak textures such as highly artificial patterns were filtered out.

### 2. Generate a dataset

Example:

```bash
blender --background --python scripts/blender_generate.py -- \
  --output data/synth_stage15 \
  --textures data/textures_selected \
  --splits train:72,val:20,test:20 \
  --duration 2.0 \
  --rate 100 \
  --camera-stride 10 \
  --resolution 256 \
  --samples 16 \
  --trajectory-profile easy \
  --trajectory-family mixed \
  --family-weights circle:0.32,figure8:0.28,vertical:0.2,noisy:0.1,straight:0.1
```

### 3. Train

```bash
python -m deepvio.train --config configs/vision_stage15.yaml
python -m deepvio.train --config configs/fusion_stage15.yaml
```

### 4. Evaluate

```bash
python -m deepvio.evaluate --config configs/vision_stage15.yaml \
  --checkpoint outputs/vision_stage15/best.pt --split test

python -m deepvio.evaluate --config configs/fusion_stage15.yaml \
  --checkpoint outputs/fusion_stage15/best.pt --split test
```

## Experiment Log

This section records the actual runs performed so far.

### Summary Table

| Experiment | Dataset | Main idea | ATE RMSE (m) | RTE RMSE (m) | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| `imu` | `data/synth` | First full IMU baseline | `0.860590` | `0.269041` | Strongest on initial dataset |
| `vision` | `data/synth` | First full visual baseline | `1.214391` | `0.352217` | Overfit |
| `fusion` | `data/synth` | First full fusion baseline | `1.217412` | `0.351557` | Did not help on small initial data |
| `imu_1500` | `data/synth_1500` | Re-run with curated textures and smaller split | `0.827441` | `0.267613` | Small IMU improvement |
| `vision_1500` | `data/synth_1500` | Visual baseline on curated data | `1.145305` | `0.359395` | Slight ATE improvement only |
| `fusion_1500` | `data/synth_1500` | Fusion baseline on curated data | `0.836765` | `0.381108` | Better ATE, poor local relative error |
| `vision_1500_aug` | `data/synth_1500` | Pair-consistent photometric augmentation | `1.079753` | `0.361554` | Small ATE gain, still weak |
| `fusion_1500_aug` | `data/synth_1500` | Same augmentation for fusion | `1.018947` | `0.357186` | Hurt drift, not useful |
| `vision_1500_easy_aug` | `data/synth_1500_easy` | Easier motion curriculum | `0.249974` | `0.072621` | Major improvement |
| `vision_stage1` | `data/synth_stage1` | Geometry-first family mix | `0.209741` | `0.064766` | Better than generic easy |
| `fusion_stage1` | `data/synth_stage1` | Fusion on Stage 1 curriculum | `0.213517` | `0.062400` | Strong fusion baseline |
| `vision_stage15` | `data/synth_stage15` | Add small `noisy` share, keep easy motion | `0.170964` | `0.065070` | Best vision result |
| `fusion_stage15` | `data/synth_stage15` | Same Stage 1.5 curriculum | `0.183793` | `0.059334` | Best fusion result |
| `vision_stage2` | `data/synth_stage2` | Full jump to medium motion | `0.326990` | `0.108479` | Regressed |
| `fusion_stage2` | `data/synth_stage2` | Same full jump for fusion | `0.326846` | `0.098604` | Regressed |
| `vision_stage2lite` | `data/synth_stage2lite` | Intermediate motion increase | `0.226935` | `0.085208` | Still regressed |
| `vision_stage16` | `data/synth_stage16` | Very small motion increase over Stage 1.5 | `0.201097` | `0.073266` | Better than Stage 2-lite, still worse than Stage 1.5 |
| `vision_stage15_geom` | `data/synth_stage15` | Geometry-aware visual head | `0.182079` | `0.064021` | Slight RTE gain, ATE still behind best vision run |
| `fusion_stage15_geom` | `data/synth_stage15` | Geometry-aware uncertainty-weighted fusion | `0.170489` | `0.063275` | Best fusion ATE so far |
| `fusion_stage17_trans_geom` | `data/synth_stage17_trans` | Translation-only motion increase | `0.201163` | `0.069800` | Regressed |
| `fusion_stage17_yaw_geom` | `data/synth_stage17_yaw` | Yaw-only motion increase | `0.176637` | `0.059865` | Best next-step generalization |
| `fusion_stage17_yaw103_geom` | `data/synth_stage17_yaw103` | Smaller yaw-only increase (`1.03`) | `0.181567` | `0.058012` | Better local error, no ATE gain |
| `fusion_stage17_yaw105_geom` | `data/synth_stage17_yaw105` | Smaller yaw-only increase (`1.05`) | `0.181235` | `0.058361` | Same pattern as `1.03` |
| `fusion_stage15_geom_axisunc` | `data/synth_stage15` | Per-axis uncertainty + partial warm start | `0.176479` | `0.058201` | Stronger RTE, smaller ATE penalty than yaw micro-sweep |

## Focused Next Plan

The current failure mode is best explained as curriculum-induced drift under motion-distribution shift, not simple model under-capacity.

The most important evidence is:

- `stage15` is stable
- `stage16` and `stage2lite` regress even with modest joint motion increases
- `fusion_stage17_yaw_geom` is much healthier than `fusion_stage17_trans_geom`
- the geometry-aware fusion model improved ATE without a larger backbone

This means the next work should stay narrowly targeted.

### Priority 1: Yaw-only curriculum micro-sweep

Keep the Stage 1.5 family mix fixed and only expand yaw in very small steps.

Executed order so far:

- `yaw_scale = 1.03`
- `yaw_scale = 1.05`
- earlier run: `yaw_scale = 1.10`

Warm-start each run from `outputs/fusion_stage15_geom/best.pt` or the best prior yaw-only checkpoint.

Reason:

- yaw-only growth was already shown to be safer than translation-only growth
- this is the cleanest way to find the stable curriculum boundary

Observed result:

- `1.03`: `ATE 0.181567`, `RTE 0.058012`
- `1.05`: `ATE 0.181235`, `RTE 0.058361`
- `1.10`: `ATE 0.176637`, `RTE 0.059865`

Interpretation:

- smaller yaw-only steps improved local relative error
- they did not improve global ATE over `fusion_stage15_geom`
- this points to drift accumulation and confidence handling as the next bottleneck, not the yaw-step size itself

### Priority 2: Uncertainty ablation and calibration

The geometry-aware fusion model already benefits from learned uncertainty, so the next step is to test whether that uncertainty is actually useful or just correlated with the loss.

Planned ablations:

- no uncertainty weighting
- uncertainty predicted but used only in the loss
- uncertainty used in both fusion and loss
- per-axis uncertainty instead of a single scalar

Reason:

- the remaining error looks like overconfident drift under slight motion shift
- better-calibrated uncertainty is more likely to help than a larger encoder

### Priority 3: Filter-backed fusion sanity check

The current evaluator composes pairwise outputs directly by dead-reckoning. That is useful for benchmarking, but it makes it hard to separate prediction error from integration drift.

Planned comparison:

- direct dead-reckoning from network outputs
- lightweight EKF-style composition using learned pose covariance

Reason:

- if the filter-backed version improves noticeably, the main issue is integration and confidence handling
- if it does not, the main issue is still the pairwise prediction itself

### Priority 4: Only then revisit translation growth

Translation-only growth has already been shown to be the brittle axis.

So translation should be revisited only after:

- a stable yaw-only envelope is identified
- uncertainty handling is better calibrated
- the filter-backed sanity check is complete

### What is intentionally not prioritized

The following ideas are deferred because they are not the most likely source of gain right now:

- a larger CNN backbone
- more recurrent depth in the visual branch
- a full seq2seq rewrite
- a major dataset-scale jump before the stable motion envelope is understood

The project already has enough evidence that the bottleneck is robustness under motion distribution shift.

## Latest Conclusion

The yaw micro-sweep changed the diagnosis slightly:

- `fusion_stage15_geom` still has the best fusion ATE: `0.170489`
- `fusion_stage17_yaw103_geom` and `fusion_stage17_yaw105_geom` improved RTE to about `0.058`
- the ATE did not improve correspondingly

So the current system is learning slightly better pairwise local motion under small yaw expansion, but the remaining drift is still dominated by trajectory composition. The next highest-value experiments are now:

1. uncertainty ablation / calibration
2. filter-backed trajectory composition sanity check
3. only after that, further curriculum expansion

## New Result: Per-Axis Uncertainty

The first uncertainty-focused code change has now been tested directly on the Stage 1.5 geometry-aware fusion baseline.

Change:

- uncertainty prediction changed from `2` grouped outputs to `6` axis-wise outputs
- fusion prior weighting changed from grouped translation/rotation precision to elementwise precision
- partial warm-start loading was added so the new model can reuse the previous geometry-aware fusion weights

Config:

- `configs/fusion_stage15_geom_axisunc.yaml`

Result:

- `fusion_stage15_geom`: `ATE 0.170489`, `RTE 0.063275`
- `fusion_stage15_geom_axisunc`: `ATE 0.176479`, `RTE 0.058201`

Interpretation:

- per-axis uncertainty clearly improved local relative error
- it did not beat the best ATE baseline, but it recovered most of the ATE gap seen in the yaw micro-sweep while keeping the stronger RTE behavior
- this is the strongest sign so far that calibration and confidence structure are the right direction for the next improvement loop

## Filter-Backed Backend Check

A lightweight diagonal Kalman backend was added to evaluation to test whether some of the remaining drift comes from direct trajectory composition rather than pairwise prediction itself.

Comparison:

- `fusion_stage15_geom` direct: `ATE 0.170489`, `RTE 0.063275`
- `fusion_stage15_geom` kalman: `ATE 0.176030`, `RTE 0.058437`
- `fusion_stage15_geom_axisunc` direct: `ATE 0.176481`, `RTE 0.058201`
- `fusion_stage15_geom_axisunc` kalman: `ATE 0.175981`, `RTE 0.056919`

Interpretation:

- the filter consistently improves local relative error
- the filter alone is not enough on the older grouped-uncertainty model
- the filter works better when paired with per-axis uncertainty
- this supports the idea that backend integration and uncertainty structure have to be tuned together

## Uncertainty Ablation Result

Three direct-composition variants were compared on the same Stage 1.5 per-axis-uncertainty architecture family:

- `fusion_stage15_geom_axisunc_nounc`
- `fusion_stage15_geom_axisunc_lossonly`
- `fusion_stage15_geom_axisunc`

Results:

- `no uncertainty`: `ATE 0.178497`, `RTE 0.058505`
- `uncertainty only in loss`: `ATE 0.191750`, `RTE 0.055779`
- `uncertainty in fusion + loss`: `ATE 0.176481`, `RTE 0.058201`

Interpretation:

- uncertainty in the loss alone gives the best local relative error, but it hurts trajectory-level ATE badly
- removing uncertainty entirely is worse than the full structured version
- the best balanced behavior still comes from using uncertainty in both training and fusion

So the next iteration should keep uncertainty-aware fusion and avoid the loss-only variant.

## Consistency-Loss Result

A short-horizon consistency term was added by pairing each training sample with the next relative-motion pair in the same sequence and penalizing disagreement between predicted and ground-truth pair-to-pair changes.

Config:

- `configs/fusion_stage15_geom_axisunc_consistency.yaml`

Result:

- `fusion_stage15_geom_axisunc`: `ATE 0.176481`, `RTE 0.058201`
- `fusion_stage15_geom_axisunc_consistency`: `ATE 0.187118`, `RTE 0.058814`

Interpretation:

- this consistency formulation did not improve either metric
- it made trajectory drift worse and slightly degraded local relative error
- so this exact second-order relative-motion consistency loss is not the right next direction

## Branch-Measurement EKF Backend

The most important missing piece from the paper sweep was then tested directly: use the learned visual and IMU branch measurements as separate estimator inputs instead of only smoothing the already fused output.

Implementation:

- the fusion model now exposes:
  - `visual_pose`
  - `visual_logvar`
  - `imu_pose`
  - `imu_logvar`
- evaluation now supports a `branch_ekf` backend that:
  - treats the IMU branch as the prior measurement
  - treats the visual branch as the update measurement
  - fuses both with diagonal covariance weighting

Results:

- `fusion_stage15_geom` direct: `ATE 0.170489`, `RTE 0.063275`
- `fusion_stage15_geom` branch_ekf: `ATE 0.150750`, `RTE 0.067524`
- `fusion_stage15_geom_axisunc` direct: `ATE 0.176481`, `RTE 0.058201`
- `fusion_stage15_geom_axisunc` branch_ekf: `ATE 0.145338`, `RTE 0.066456`

Interpretation:

- this is the strongest ATE improvement obtained so far
- it confirms that the missing piece was estimator-coupled measurement fusion
- it also shows the tradeoff clearly:
  - trajectory drift improves substantially
  - local pairwise RTE worsens somewhat

Current best ATE result:

- `fusion_stage15_geom_axisunc` with `branch_ekf`: `ATE 0.145338`

## Branch-EKF Backend Sweep

The `branch_ekf` backend was tuned by sweeping the process-noise scale while keeping the same checkpoint fixed.

Results on `fusion_stage15_geom_axisunc`:

- `q x0.25`: `ATE 0.145336`, `RTE 0.066455`
- `q x0.5`: `ATE 0.145337`, `RTE 0.066457`
- `q x1.0`: `ATE 0.145341`, `RTE 0.066458`
- `q x2.0`: `ATE 0.145340`, `RTE 0.066458`
- `q x4.0`: `ATE 0.145342`, `RTE 0.066460`

Interpretation:

- the branch-EKF backend is very insensitive to this process-noise sweep
- the backend is already operating in a stable regime
- further gains are unlikely to come from scalar process-noise tuning alone

Best current setting:

- `branch_ekf`, `process_noise_scale = 0.25`

## Content-Aware Branch-EKF Check

The next backend refinement was to use the visual `content` score to inflate visual covariance on weak visual frames before the branch-EKF update.

Implementation:

- `deepvio/evaluate.py` now supports:
  - `--content-scale`
  - `--num-workers` for sandbox-safe single-worker evaluation
- `deepvio/utils/geometry.py` now supports content-aware visual covariance inflation inside `branch_ekf_relative_poses`

Results on `fusion_stage15_geom_axisunc`, `branch_ekf`, `process_noise_scale = 0.25`:

- `content x0.0`: `ATE 0.145334`, `RTE 0.066453`
- `content x0.5`: `ATE 0.145334`, `RTE 0.066453`
- `content x1.0`: `ATE 0.145334`, `RTE 0.066453`
- `content x2.0`: `ATE 0.145334`, `RTE 0.066453`
- `content x4.0`: `ATE 0.145334`, `RTE 0.066453`

Diagnostic:

- the predicted content score is effectively saturated on the Stage 1.5 test set:
  - `min 0.999990`
  - `max 0.999992`
  - `mean 0.999991`
  - `std 3.4e-7`

Interpretation:

- content-aware covariance inflation currently does nothing meaningful
- the issue is not the backend formula
- the issue is that the content head is not calibrated and carries almost no dynamic range
- this should not be treated as an active improvement until the content signal itself is retrained or reformulated

## Measurement-Model Branch Supervision

The next model change was to train the branch measurements more explicitly instead of only supervising the fused output.

Implementation:

- `VisualEncoder` now exposes:
  - `planar_pose = [tx, ty, tz, yaw]`
  - `residual_pose = [roll, pitch]`
- `FusionNet` now returns:
  - `visual_planar_pose`
  - `visual_residual_pose`
- `PoseLoss` now supports direct auxiliary supervision for:
  - visual planar measurement
  - visual residual measurement
  - IMU branch measurement
- experiment config:
  - `configs/fusion_stage15_geom_axisunc_measure.yaml`

Auxiliary weights used:

- `visual_planar_aux_weight = 0.08`
- `visual_residual_aux_weight = 0.03`
- `imu_aux_weight = 0.03`

Results from the best early checkpoint:

- `fusion_stage15_geom_axisunc` direct: `ATE 0.176481`, `RTE 0.058201`
- `fusion_stage15_geom_axisunc_measure` direct: `ATE 0.177579`, `RTE 0.059839`
- `fusion_stage15_geom_axisunc` branch_ekf: `ATE 0.145334`, `RTE 0.066453`
- `fusion_stage15_geom_axisunc_measure` branch_ekf: `ATE 0.146149`, `RTE 0.066369`

Interpretation:

- direct composition got worse on both ATE and RTE
- branch-EKF kept nearly the same behavior, with a tiny RTE improvement but worse ATE
- this specific measurement-supervision weighting does not outperform the current best baseline

Conclusion:

- explicit branch measurement supervision is a reasonable direction
- this first weighting is not the right one
- the branch-EKF baseline remains the best trajectory result

## Warp-Supervised Visual Measurement

The next measurement-model change introduced an explicit planar image-warp target derived from the rendered camera geometry.

Implementation:

- `VIODataset` now computes a normalized warp target per pair from:
  - `states.csv`
  - `intrinsics.json`
- the warp target is:
  - `[tx_img / W, ty_img / H, log(scale), yaw_img]`
- `VisualEncoder` now includes a dedicated `warp_head`
- `FusionNet` exposes `visual_warp`
- `PoseLoss` now supports `visual_warp_aux_weight`
- experiment config:
  - `configs/fusion_stage15_geom_axisunc_warp.yaml`

Results from the best early checkpoint:

- baseline `fusion_stage15_geom_axisunc` direct: `ATE 0.176481`, `RTE 0.058201`
- `fusion_stage15_geom_axisunc_warp` direct: `ATE 0.181591`, `RTE 0.057086`
- baseline `fusion_stage15_geom_axisunc` branch_ekf: `ATE 0.145334`, `RTE 0.066453`
- `fusion_stage15_geom_axisunc_warp` branch_ekf: `ATE 0.144530`, `RTE 0.066427`

Interpretation:

- direct dead-reckoning got worse in ATE but better in RTE
- branch-EKF improved on both ATE and RTE relative to the previous best backend result
- this is the first model-side change after branch-EKF that produced a real improvement in the final trajectory metric

Current best result:

- `fusion_stage15_geom_axisunc_warp` + `branch_ekf`
- `ATE 0.144530`
- `RTE 0.066427`

### Run 0: Smoke Test

Experiment:

- `smoke_imu`

Purpose:

- verify that data generation, training, checkpointing, and evaluation all work end to end

Result:

- `ATE 0.092865`
- `RTE 0.205543`

This run is not meaningful scientifically. It was only a pipeline check.

### Run 1: First Full Baseline On `data/synth`

Dataset:

- `train:120`
- `val:20`
- `test:20`
- `duration=2.0`
- `rate=100`
- `camera_stride=10`

Pair counts:

- train: `2400`
- val: `400`
- test: `400`

Results:

- `imu`: `ATE 0.860590`, `RTE 0.269041`
- `vision`: `ATE 1.214391`, `RTE 0.352217`
- `fusion`: `ATE 1.217412`, `RTE 0.351557`

What this showed:

- The pipeline was correct.
- The IMU branch was the most stable branch initially.
- The visual branch was too weak to help fusion.
- Architecture changes would have been premature at this point.

### Run 2: Curated Textures And `synth_1500`

Dataset:

- curated `data/textures_selected/`
- about `1500` rendered training images
- split used for training:
  - `train:72`
  - `val:20`
  - `test:20`

Results:

- `imu_1500`: `ATE 0.827441`, `RTE 0.267613`
- `vision_1500`: `ATE 1.145305`, `RTE 0.359395`
- `fusion_1500`: `ATE 0.836765`, `RTE 0.381108`

Interpretation:

- Texture curation helped a little.
- Vision remained weak.
- Fusion improved in drift relative to the first fusion run, but local pairwise quality was still poor.

### Run 3: Photometric Augmentation

Change:

- Added pair-consistent photometric augmentation in [deepvio/data/dataset.py](deepvio/data/dataset.py)

Results:

- `vision_1500_aug`: `ATE 1.079753`, `RTE 0.361554`
- `fusion_1500_aug`: `ATE 1.018947`, `RTE 0.357186`

Interpretation:

- Augmentation alone was not enough.
- Vision got a small ATE gain.
- Fusion got worse on ATE, so augmentation was not the main missing ingredient.

### Run 4: Easy-Trajectory Curriculum

Dataset:

- `data/synth_1500_easy`

Result:

- `vision_1500_easy_aug`: `ATE 0.249974`, `RTE 0.072621`

What changed:

- Motion difficulty was reduced substantially.

Why it mattered:

- This was the first strong proof that the visual branch was not fundamentally broken.
- The main issue was trajectory distribution, not missing model capacity.

### Run 5: Stage 1 Geometry-First Curriculum

Dataset:

- `data/synth_stage1`
- profile: `easy`
- weighted family mix:
  - `circle: 0.40`
  - `figure8: 0.35`
  - `vertical: 0.15`
  - `straight: 0.10`

Observed train family count:

- `circle: 32`
- `figure8: 25`
- `vertical: 9`
- `straight: 6`

Results:

- `vision_stage1`: `ATE 0.209741`, `RTE 0.064766`
- `fusion_stage1`: `ATE 0.213517`, `RTE 0.062400`

Interpretation:

- Structured motion families beat the generic easy generator.
- `circle` and `figure8` provided the right parallax signal.
- The fusion branch started to become competitive for local relative motion.

### Run 6: Stage 1.5 Rebalanced Curriculum

Dataset:

- `data/synth_stage15`
- profile: `easy`
- weighted family mix:
  - `circle: 0.32`
  - `figure8: 0.28`
  - `vertical: 0.20`
  - `noisy: 0.10`
  - `straight: 0.10`

Observed train family count:

- `circle: 25`
- `figure8: 22`
- `vertical: 14`
- `noisy: 5`
- `straight: 6`

Observed motion scale:

- mean pair translation: `0.053724 m`
- mean pair rotation: `0.009004 rad`

Results:

- `vision_stage15`: `ATE 0.170964`, `RTE 0.065070`
- `fusion_stage15`: `ATE 0.183793`, `RTE 0.059334`

Family-level interpretation:

- `vertical` remained the easiest family.
- `circle` and `figure8` were still learnable at this motion scale.
- A small amount of `noisy` motion improved robustness without destabilizing training.

This is the best overall curriculum so far.

### Run 7: Stage 2 Full Motion Jump

Dataset:

- `data/synth_stage2`
- profile: `medium`
- weighted family mix:
  - `circle: 0.30`
  - `figure8: 0.30`
  - `vertical: 0.15`
  - `noisy: 0.15`
  - `straight: 0.10`

Observed motion scale:

- mean pair translation: `0.102275 m`
- mean pair rotation: `0.025861 rad`

Warm-start:

- `vision_stage2` initialized from `outputs/vision_stage1/best.pt`
- `fusion_stage2` initialized from `outputs/fusion_stage1/best.pt`

Results:

- `vision_stage2`: `ATE 0.326990`, `RTE 0.108479`
- `fusion_stage2`: `ATE 0.326846`, `RTE 0.098604`

Interpretation:

- The jump from Stage 1.5-scale motion to full medium motion was too large.
- `circle` and `figure8` degraded badly.
- This was a curriculum failure, not a code failure.

### Run 8: Stage 2-Lite Intermediate Motion Increase

Change:

- Added explicit trajectory scaling controls to [scripts/blender_generate.py](scripts/blender_generate.py):
  - `--translation-scale`
  - `--rotation-scale`
  - `--yaw-scale`

Dataset:

- `data/synth_stage2lite`
- same family distribution as Stage 1.5
- profile: `easy`
- extra scales:
  - translation `1.35`
  - rotation `1.5`
  - yaw `1.5`

Observed motion scale:

- mean pair translation: `0.072405 m`
- mean pair rotation: `0.013527 rad`

Warm-start:

- `vision_stage2lite` initialized from `outputs/vision_stage15/best.pt`

Result:

- `vision_stage2lite`: `ATE 0.226935`, `RTE 0.085208`

Interpretation:

- Even this intermediate jump still hurt the visual branch.
- The safe regime is closer to Stage 1.5 than to Stage 2.

### Run 9: Stage 16 Very Small Motion Increase

Dataset:

- `data/synth_stage16`
- same family distribution as Stage 1.5
- profile: `easy`
- extra scales:
  - translation `1.15`
  - rotation `1.05`
  - yaw `1.10`

Observed motion scale:

- mean pair translation: `0.061727 m`
- mean pair rotation: `0.009785 rad`

Warm-start:

- `vision_stage16` initialized from `outputs/vision_stage15/best.pt`

Result:

- `vision_stage16`: `ATE 0.201097`, `RTE 0.073266`

Interpretation:

- This was better than `stage2lite`, so the smaller increase was the right direction.
- It still did not beat `stage15`, so the current optimum remains the Stage 1.5 curriculum.
- The safe curriculum boundary is now better localized: it lies between `stage15` and `stage16`, not between `stage16` and `stage2lite`.

### Run 10: Geometry-Aware Architecture Revision

Changes:

- revised [deepvio/models/networks.py](deepvio/models/networks.py) to add:
  - correlation-aware visual encoding
  - planar-biased visual pose decomposition
  - branch uncertainty prediction
  - uncertainty-aware fusion of visual and IMU pose priors
- revised [deepvio/losses.py](deepvio/losses.py) to use heteroscedastic branch uncertainty
- revised [deepvio/train.py](deepvio/train.py) warm-start behavior to deserialize checkpoints on CPU first

Results on `data/synth_stage15`:

- `vision_stage15_geom`: `ATE 0.182079`, `RTE 0.064021`
- `fusion_stage15_geom`: `ATE 0.170489`, `RTE 0.063275`

Interpretation:

- The geometry-aware visual head did not beat `vision_stage15` on ATE, but slightly improved local relative error.
- The geometry-aware fusion model improved ATE substantially over `fusion_stage15` and is now the best fusion model so far.
- This is the first architecture change that produced a meaningful improvement rather than only a curriculum improvement.

### Run 11: One-Factor Trajectory Sweep From The Geometry-Aware Fusion Model

Datasets:

- `data/synth_stage17_trans`
  - translation scale `1.15`
  - rotation scale `1.0`
  - yaw scale `1.0`
- `data/synth_stage17_yaw`
  - translation scale `1.0`
  - rotation scale `1.0`
  - yaw scale `1.10`

Observed motion scales:

- `synth_stage17_trans`: mean pair translation `0.061727 m`, mean pair rotation `0.009004 rad`
- `synth_stage17_yaw`: mean pair translation `0.053724 m`, mean pair rotation `0.009669 rad`

Warm-start:

- both runs initialized from `outputs/fusion_stage15_geom/best.pt`

Results:

- `fusion_stage17_trans_geom`: `ATE 0.201163`, `RTE 0.069800`
- `fusion_stage17_yaw_geom`: `ATE 0.176637`, `RTE 0.059865`

Interpretation:

- Translation-only expansion clearly regressed.
- Yaw-only expansion was much healthier and stayed close to the best fusion ATE while improving local relative error relative to `fusion_stage15_geom`.
- This suggests yaw is the safer next curriculum axis, while translation magnitude is still the more brittle factor.

## What We Learned

The main findings from the experiments are:

1. The dataset and curriculum matter more than compute at the current stage.
2. The visual branch can work very well when trajectory families are structured correctly.
3. Sudden increases in motion magnitude break both visual and fusion generalization.
4. A small amount of noise helps, but only when base motion remains easy enough.
5. `circle`, `figure8`, and `vertical` are the useful training families.
6. `straight` is useful as a small regularizer, not as a dominant family.

## Best Current Artifacts

Use these in the report unless a better run replaces them:

- [outputs/vision_stage15/best.pt](outputs/vision_stage15/best.pt)
- [outputs/fusion_stage15_geom/best.pt](outputs/fusion_stage15_geom/best.pt)
- [outputs/vision_stage15/eval_test/trajectory_3d.png](outputs/vision_stage15/eval_test/trajectory_3d.png)
- [outputs/fusion_stage15_geom/eval_test/trajectory_3d.png](outputs/fusion_stage15_geom/eval_test/trajectory_3d.png)
- [outputs/vision_stage15/eval_test/metrics.json](outputs/vision_stage15/eval_test/metrics.json)
- [outputs/fusion_stage15_geom/eval_test/metrics.json](outputs/fusion_stage15_geom/eval_test/metrics.json)

## Recommended Next Step

Do not jump to A100 yet.

The next technically justified experiment is:

- keep the `stage15` family mix
- do not increase translation, roll/pitch, and yaw together again
- continue from the geometry-aware fusion model
- prefer yaw-only expansion before translation-only expansion
- keep translation magnitude at the Stage 1.5 level until yaw-only expansion is stable

That is now the cleanest test for expanding the curriculum without losing the gains from Stage 1.5.
