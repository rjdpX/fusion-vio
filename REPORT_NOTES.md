# Report Notes: Phase 2 Deep Visual-Inertial Odometry

This document is a report-oriented summary of the implemented system, the experiment progression, the final results to present, and the main conclusions.

## 1. Objective

The goal of this project is to predict the relative pose between two downward-facing camera frames using:

- two RGB frames only
- IMU measurements only
- RGB frames plus IMU measurements between them

The predicted relative poses are then composed through dead-reckoning to reconstruct full trajectories, which are compared against synthetic ground truth.

## 2. Final System Implemented

### 2.1 Dataset generation

Synthetic data is generated in Blender using:

- a large textured plane
- a downward-looking monocular camera
- synthetic trajectories with bounded roll and pitch
- synchronized state generation
- rendered RGB frames
- synthetic IMU samples derived from ground-truth motion

For each sequence, the generator writes:

- `images/`
- `imu.csv`
- `states.csv`
- `pairs.csv`
- `intrinsics.json`

Useful code:

- [scripts/blender_generate.py](scripts/blender_generate.py)

### 2.2 IMU synthesis

The IMU is computed from ground-truth camera motion using finite differences:

- velocity from position differences
- acceleration from second differences
- angular velocity from quaternion differences
- gravity compensation
- additive Gaussian accelerometer and gyroscope noise

This is a simplified but adequate inertial model for the assignment constraints.

### 2.3 Network architecture

Implemented in [deepvio/models/networks.py](deepvio/models/networks.py).

There are three branches:

#### Vision branch

- shared `ResNet-34` encoder on image `t` and image `t+1`
- pooled features `p0` and `p1`
- motion representation formed from:
  - `p0`
  - `p1`
  - `p1 - p0`
  - `|p1 - p0|`
- linear projection
- MLP pose head

#### IMU branch

- linear projection from `6 -> hidden_dim`
- `2-layer` bidirectional LSTM
- attention pooling
- linear projection
- MLP pose head

#### Fusion branch

- visual encoder + IMU encoder
- cross-modal `MultiheadAttention`
- learned gate:
  - `alpha = sigmoid(g([v, i]))`
- fused embedding:
  - `z = alpha * v + (1 - alpha) * i`
- MLP pose head

### 2.4 Architecture diagram

```mermaid
flowchart TD
    A0[Image t] --> A1[Shared ResNet-34]
    A2[Image t+1] --> A1
    A1 --> A3[Pool features]
    A3 --> A4[Concat p0, p1, p1-p0, |p1-p0|]
    A4 --> A5[Projection]
    A5 --> A6[Vision pose head]

    B0[IMU window N x 6] --> B1[Linear]
    B1 --> B2[2-layer BiLSTM]
    B2 --> B3[Attention pooling]
    B3 --> B4[Projection]
    B4 --> B5[IMU pose head]

    A5 --> C0[Cross-modal attention]
    B4 --> C0
    C0 --> C1[Learned modality gate]
    C1 --> C2[Fusion pose head]
```

## 3. Training setup

Implemented in [deepvio/train.py](deepvio/train.py).

Training features:

- CUDA
- AMP
- TF32
- `torch.compile`
- `AdamW`
- cosine LR schedule
- gradient clipping
- early stopping
- checkpoint warm-starting

Warm-start loading now deserializes checkpoints on CPU before copying weights to CUDA. This removed avoidable GPU-memory pressure during initialization.

Base settings:

- hidden dimension: `256`
- default batch size: `96`
- default learning rate: `3e-4`
- translation weight: `1.0`
- rotation weight: `12.0`

## 4. Evaluation setup

Implemented in [deepvio/evaluate.py](deepvio/evaluate.py).

Evaluation outputs:

- pairwise relative predictions
- dead-reckoned trajectories
- `ATE RMSE`
- `RTE RMSE`
- 3D trajectory plots

Artifacts used for reporting:

- [outputs/imu_1500/eval_test/trajectory_3d.png](outputs/imu_1500/eval_test/trajectory_3d.png)
- [outputs/vision_stage15/eval_test/trajectory_3d.png](outputs/vision_stage15/eval_test/trajectory_3d.png)
- [outputs/fusion_stage15/eval_test/trajectory_3d.png](outputs/fusion_stage15/eval_test/trajectory_3d.png)

## 5. Experimental progression

The main insight from the project is that trajectory curriculum mattered more than raw compute.

### 5.1 Initial baseline on `data/synth`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `imu` | `0.860590` | `0.269041` |
| `vision` | `1.214391` | `0.352217` |
| `fusion` | `1.217412` | `0.351557` |

Conclusion:

- the pipeline worked
- IMU was strongest initially
- the visual stream was not yet learning useful geometry

### 5.2 Curated textures and `synth_1500`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `imu_1500` | `0.827441` | `0.267613` |
| `vision_1500` | `1.145305` | `0.359395` |
| `fusion_1500` | `0.836765` | `0.381108` |

Conclusion:

- better textures helped slightly
- not enough to fix visual learning

### 5.3 Augmentation-only attempt

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_1500_aug` | `1.079753` | `0.361554` |
| `fusion_1500_aug` | `1.018947` | `0.357186` |

Conclusion:

- augmentation alone was not the main missing ingredient

### 5.4 Easier motion curriculum

Result:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_1500_easy_aug` | `0.249974` | `0.072621` |

Conclusion:

- the model could learn once motion difficulty was reduced
- the main issue was trajectory distribution

### 5.5 Stage 1 geometry-first curriculum

Dataset emphasis:

- `circle`
- `figure8`
- `vertical`
- small amount of `straight`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage1` | `0.209741` | `0.064766` |
| `fusion_stage1` | `0.213517` | `0.062400` |

Conclusion:

- structured trajectory families were better than generic easy motion

### 5.6 Stage 1.5 rebalanced curriculum

Dataset emphasis:

- same easy-scale motion
- more `vertical`
- small amount of `noisy`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage15` | `0.170964` | `0.065070` |
| `fusion_stage15` | `0.183793` | `0.059334` |

This is the best result so far.

Conclusion:

- adding a small noisy component improved robustness
- keeping motion scale easy was critical

### 5.6b Geometry-aware architecture revision on Stage 1.5

Changes:

- correlation-aware visual encoder
- planar-biased visual pose head
- branch uncertainty prediction
- uncertainty-weighted fusion of visual and IMU pose priors

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage15_geom` | `0.182079` | `0.064021` |
| `fusion_stage15_geom` | `0.170489` | `0.063275` |

Conclusion:

- the visual geometry-aware model slightly improved local relative error but did not beat the best visual ATE
- the geometry-aware fusion model improved ATE substantially and is now the best fusion model so far
- this is the first architecture change that gave a material gain

### 5.10 One-factor trajectory sweep from the geometry-aware fusion model

Datasets:

- `synth_stage17_trans`: translation-only increase
- `synth_stage17_yaw`: yaw-only increase

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `fusion_stage17_trans_geom` | `0.201163` | `0.069800` |
| `fusion_stage17_yaw_geom` | `0.176637` | `0.059865` |

Conclusion:

- translation-only expansion clearly regressed
- yaw-only expansion was much more stable
- yaw is the safer next curriculum axis

### 5.11 Yaw micro-sweep around Stage 1.5

Datasets:

- `synth_stage17_yaw103`
- `synth_stage17_yaw105`

These runs kept the Stage 1.5 family mix fixed and changed only yaw scale:

- `1.03`
- `1.05`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `fusion_stage17_yaw103_geom` | `0.181567` | `0.058012` |
| `fusion_stage17_yaw105_geom` | `0.181235` | `0.058361` |

Comparison to previous references:

- `fusion_stage15_geom`: `ATE 0.170489`, `RTE 0.063275`
- `fusion_stage17_yaw_geom`: `ATE 0.176637`, `RTE 0.059865`

Conclusion:

- smaller yaw-only steps improved local relative error
- neither small yaw step improved ATE over the Stage 1.5 geometry-aware baseline
- the remaining weakness is no longer just curriculum size; it is trajectory drift accumulation

### 5.12 Per-axis uncertainty on the Stage 1.5 geometry-aware fusion model

Architecture/training changes:

- uncertainty head changed from `2` outputs to `6` outputs
- fusion prior weighting changed from grouped translation/rotation precision to axis-wise precision
- partial checkpoint warm start was added to reuse compatible weights from `fusion_stage15_geom`

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `fusion_stage15_geom` | `0.170489` | `0.063275` |
| `fusion_stage15_geom_axisunc` | `0.176479` | `0.058201` |

Conclusion:

- per-axis uncertainty improved RTE noticeably
- ATE stayed slightly worse than the best baseline
- this supports the hypothesis that uncertainty structure is more important than further tiny curriculum changes

### 5.13 Filter-backed backend sanity check

A lightweight diagonal Kalman backend was added in evaluation to smooth relative pose predictions using the model's predicted uncertainty.

Results:

| Experiment | Backend | ATE (m) | RTE (m) |
| --- | --- | ---: | ---: |
| `fusion_stage15_geom` | `direct` | `0.170489` | `0.063275` |
| `fusion_stage15_geom` | `kalman` | `0.176030` | `0.058437` |
| `fusion_stage15_geom_axisunc` | `direct` | `0.176481` | `0.058201` |
| `fusion_stage15_geom_axisunc` | `kalman` | `0.175981` | `0.056919` |

Conclusion:

- the filter reduces local relative error in both cases
- the filter alone does not improve the original grouped-uncertainty baseline
- the filter becomes more useful when paired with per-axis uncertainty
- this indicates the backend and uncertainty model should be developed together rather than separately

### 5.14 Uncertainty ablation on the per-axis uncertainty model family

Three direct-composition variants were compared on the same Stage 1.5 fusion setup:

| Experiment | Uncertainty use | ATE (m) | RTE (m) |
| --- | --- | ---: | ---: |
| `fusion_stage15_geom_axisunc_nounc` | none | `0.178497` | `0.058505` |
| `fusion_stage15_geom_axisunc_lossonly` | loss only | `0.191750` | `0.055779` |
| `fusion_stage15_geom_axisunc` | fusion + loss | `0.176481` | `0.058201` |

Conclusion:

- uncertainty in the loss alone sharpens pairwise local prediction but hurts trajectory-level drift badly
- removing uncertainty entirely is also weaker than the full structured version
- the best balanced result comes from using uncertainty in both loss and fusion

### 5.15 Short-horizon consistency loss on the per-axis uncertainty model

Implementation:

- each training sample was paired with the next relative-motion pair in the same sequence
- an additional Smooth L1 penalty was applied to match the change between consecutive predicted relative motions to the change between consecutive ground-truth relative motions

Result:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `fusion_stage15_geom_axisunc` | `0.176481` | `0.058201` |
| `fusion_stage15_geom_axisunc_consistency` | `0.187118` | `0.058814` |

Conclusion:

- this specific consistency term did not help
- it worsened ATE and slightly worsened RTE
- it should not be kept as the default training objective

### 5.16 Branch-measurement EKF backend

Following the literature review, the next missing component tested was an estimator-coupled backend that uses separate learned branch measurements instead of only smoothing the final fused output.

Implementation:

- IMU branch output used as the prior measurement
- visual branch output used as the update measurement
- branch-specific predicted variances used as diagonal covariances

Results:

| Experiment | Backend | ATE (m) | RTE (m) |
| --- | --- | ---: | ---: |
| `fusion_stage15_geom` | `direct` | `0.170489` | `0.063275` |
| `fusion_stage15_geom` | `branch_ekf` | `0.150750` | `0.067524` |
| `fusion_stage15_geom_axisunc` | `direct` | `0.176481` | `0.058201` |
| `fusion_stage15_geom_axisunc` | `branch_ekf` | `0.145338` | `0.066456` |

Conclusion:

- this is the first major ATE improvement after the curriculum stabilized
- the best result so far is now the per-axis uncertainty model with the branch-measurement EKF backend
- the improvement comes at the cost of somewhat worse pairwise RTE
- this strongly supports the paper-based diagnosis that estimator-coupled learned measurements were the missing ingredient

### 5.17 Branch-EKF process-noise sweep

The branch-measurement EKF backend was then tuned by sweeping the process-noise scale on the best per-axis uncertainty checkpoint.

| Process-noise scale | ATE (m) | RTE (m) |
| ---: | ---: | ---: |
| `0.25` | `0.145336` | `0.066455` |
| `0.5` | `0.145337` | `0.066457` |
| `1.0` | `0.145341` | `0.066458` |
| `2.0` | `0.145340` | `0.066458` |
| `4.0` | `0.145342` | `0.066460` |

Conclusion:

- the branch-EKF backend is almost insensitive to this scalar process-noise sweep
- the estimator is already in a stable regime
- further backend-only tuning of this scalar is unlikely to provide meaningful additional gains

### 5.18 Content-aware branch-EKF check

The next backend refinement used the predicted visual `content` score to inflate visual covariance on low-quality visual frames before the branch-EKF update.

This did not move the metrics in any meaningful way.

| Content scale | ATE (m) | RTE (m) |
| ---: | ---: | ---: |
| `0.0` | `0.145334` | `0.066453` |
| `0.5` | `0.145334` | `0.066453` |
| `1.0` | `0.145334` | `0.066453` |
| `2.0` | `0.145334` | `0.066453` |
| `4.0` | `0.145334` | `0.066453` |

Diagnostic:

- predicted content is saturated on the test set:
  - `min 0.999990`
  - `max 0.999992`
  - `mean 0.999991`
  - `std 3.4e-7`

Conclusion:

- content-aware covariance inflation is not useful in the current model
- the limiting factor is the content head, not the backend logic
- this should be considered infrastructure only, not a validated improvement

### 5.19 Measurement-model branch supervision

The next model-side change explicitly supervised the branch measurements that feed the backend, instead of only supervising the fused output.

Changes:

- exposed `visual_planar_pose = [tx, ty, tz, yaw]`
- exposed `visual_residual_pose = [roll, pitch]`
- added auxiliary ground-truth supervision on:
  - visual planar measurement
  - visual residual measurement
  - IMU branch measurement

Auxiliary weights:

- `visual_planar_aux_weight = 0.08`
- `visual_residual_aux_weight = 0.03`
- `imu_aux_weight = 0.03`

Results:

| Experiment | Backend | ATE (m) | RTE (m) |
| --- | --- | ---: | ---: |
| `fusion_stage15_geom_axisunc` | `direct` | `0.176481` | `0.058201` |
| `fusion_stage15_geom_axisunc_measure` | `direct` | `0.177579` | `0.059839` |
| `fusion_stage15_geom_axisunc` | `branch_ekf` | `0.145334` | `0.066453` |
| `fusion_stage15_geom_axisunc_measure` | `branch_ekf` | `0.146149` | `0.066369` |

Conclusion:

- the direct model got worse
- the branch-EKF behavior stayed very close to baseline
- this first branch-supervision weighting is not an improvement over the current best model

### 5.20 Warp-supervised visual measurement

The next measurement-model change used an explicit planar image-warp target derived from the rendered camera geometry instead of only supervising pose components.

Changes:

- computed a normalized warp target per pair from `states.csv` and `intrinsics.json`
- target parameterization:
  - image translation
  - log scale
  - image-plane yaw
- added a dedicated visual `warp_head`
- added warp auxiliary supervision during training

Results:

| Experiment | Backend | ATE (m) | RTE (m) |
| --- | --- | ---: | ---: |
| `fusion_stage15_geom_axisunc` | `direct` | `0.176481` | `0.058201` |
| `fusion_stage15_geom_axisunc_warp` | `direct` | `0.181591` | `0.057086` |
| `fusion_stage15_geom_axisunc` | `branch_ekf` | `0.145334` | `0.066453` |
| `fusion_stage15_geom_axisunc_warp` | `branch_ekf` | `0.144530` | `0.066427` |

Conclusion:

- raw direct composition did not improve
- the backend-coupled result improved on both ATE and RTE
- this is the new best overall result in the project so far

Current best:

- `fusion_stage15_geom_axisunc_warp` + `branch_ekf`
- `ATE 0.144530`
- `RTE 0.066427`

### 5.7 Stage 2 full jump

Results:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage2` | `0.326990` | `0.108479` |
| `fusion_stage2` | `0.326846` | `0.098604` |

Conclusion:

- the jump to `medium` motion was too large
- both vision and fusion regressed

### 5.8 Stage 2-lite intermediate motion increase

Result:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage2lite` | `0.226935` | `0.085208` |

Conclusion:

- even the intermediate jump still hurt performance
- the curriculum must be expanded more gradually

### 5.9 Stage 16 very small motion increase

Dataset:

- same family distribution as Stage 1.5
- `translation-scale 1.15`
- `rotation-scale 1.05`
- `yaw-scale 1.10`

Observed motion scale:

- mean pair translation: `0.061727 m`
- mean pair rotation: `0.009785 rad`

Result:

| Experiment | ATE (m) | RTE (m) |
| --- | ---: | ---: |
| `vision_stage16` | `0.201097` | `0.073266` |

Conclusion:

- this was better than `stage2lite`
- it still did not beat `stage15`
- the optimum remains at Stage 1.5
- the safe curriculum boundary is now localized more tightly

## 6. Final results to present

For the final comparison, the best available models are:

| Modality | Experiment | ATE RMSE (m) | RTE RMSE (m) |
| --- | --- | ---: | ---: |
| IMU only | `imu_1500` | `0.827441` | `0.267613` |
| Vision only | `vision_stage15` | `0.170964` | `0.065070` |
| Vision + IMU | `fusion_stage15_geom` | `0.170489` | `0.063275` |

Recommended interpretation:

- `vision_stage15` remains the best vision-only model
- `fusion_stage15_geom` is now the best fusion model by ATE
- `fusion_stage15` still retains the best fusion RTE
- `fusion_stage17_yaw_geom` is the best indication that yaw-only curriculum expansion is workable
- the inertial-only model is much weaker than the visual curriculum models on this synthetic task

## 7. Family-level behavior on the best curriculum

Stage 1.5 family breakdown:

### Vision Stage 1.5

| Family | Count | Mean ATE (m) | Mean RTE (m) |
| --- | ---: | ---: | ---: |
| `circle` | `4` | `0.2309` | `0.0719` |
| `figure8` | `8` | `0.2486` | `0.0792` |
| `noisy` | `1` | `0.1432` | `0.0736` |
| `straight` | `2` | `0.0276` | `0.0864` |
| `vertical` | `5` | `0.0616` | `0.0267` |

### Fusion Stage 1.5

| Family | Count | Mean ATE (m) | Mean RTE (m) |
| --- | ---: | ---: | ---: |
| `circle` | `4` | `0.2340` | `0.0706` |
| `figure8` | `8` | `0.2448` | `0.0662` |
| `noisy` | `1` | `0.1330` | `0.0768` |
| `straight` | `2` | `0.1305` | `0.0779` |
| `vertical` | `5` | `0.0775` | `0.0284` |

Interpretation:

- `vertical` is the easiest family
- `circle` and `figure8` are the main geometry-learning families
- these are the families that start failing first when motion scale increases

## 8. Figures to include in the report

Recommended figures:

1. architecture diagram from this document or the README
2. one synthetic scene / texture example from the dataset
3. best trajectory plot for:
   - IMU only:
     - [outputs/imu_1500/eval_test/trajectory_3d.png](outputs/imu_1500/eval_test/trajectory_3d.png)
   - Vision only:
     - [outputs/vision_stage15/eval_test/trajectory_3d.png](outputs/vision_stage15/eval_test/trajectory_3d.png)
   - Fusion:
     - [outputs/fusion_stage15_geom/eval_test/trajectory_3d.png](outputs/fusion_stage15_geom/eval_test/trajectory_3d.png)
4. experiment summary table showing the curriculum progression

## 9. Main conclusions

The strongest conclusions from the project are:

1. trajectory design mattered more than model complexity at this stage
2. curriculum learning was necessary for the visual branch
3. structured geometric motion families were more effective than generic random motion
4. large increases in motion difficulty caused immediate regression
5. the best current regime is the Stage 1.5 curriculum
6. even a small joint increase in translation, roll/pitch, and yaw still hurts visual performance
7. a geometry-aware uncertainty-weighted fusion architecture improves trajectory quality over the previous fusion baseline
8. translation magnitude is still the most fragile curriculum axis, while yaw-only expansion is much safer
9. smaller yaw-only steps improve pairwise RTE but do not yet reduce trajectory-level ATE, which points to uncertainty handling and temporal integration as the next bottleneck
10. per-axis uncertainty improves local relative error further, reinforcing that confidence modeling is a productive direction
11. a filter-backed backend helps most when the uncertainty model is more expressive; filtering alone is not a universal fix
12. uncertainty used only in the loss is not enough; uncertainty-aware fusion is necessary for the best ATE/RTE tradeoff
13. the tested short-horizon second-order consistency loss did not improve drift and should be treated as a negative result
14. estimator-coupled branch measurement fusion produces the strongest ATE improvement seen so far and is the first change that clearly fixes a large part of the drift
15. scalar process-noise tuning in the branch-EKF backend has negligible effect, so the remaining gains will need better measurement models or richer backend structure

## 10. Recommended next experiment

The next clean experiment should start from the geometry-aware fusion model and keep the Stage 1.5 family distribution while prioritizing:

- yaw-only expansion first
- translation increases later and more cautiously

That is the next controlled test before moving to larger-scale compute.

## 11. Focused ablation plan

The current evidence does not support a broad redesign. The failure mode is more specific:

- the model learns the Stage 1.5 envelope well
- drift rises when motion magnitude shifts
- yaw-only expansion is safer than translation-only expansion
- uncertainty-aware geometry-aware fusion already improved the best fusion ATE

So the next experiments should target robustness, not capacity.

### 11.1 Completed: yaw-only curriculum micro-sweep

Keep the Stage 1.5 family mix unchanged and vary only yaw scale:

- `1.03`
- `1.05`
- `1.08`
- `1.10`

Warm-start each run from `fusion_stage15_geom` or the best previous yaw-only checkpoint.

Success criterion:

- hold `RTE` near the current best fusion range
- avoid the ATE jump seen in translation-only expansion

Observed outcome so far:

- `1.03` and `1.05` improved `RTE`
- neither improved `ATE`

Interpretation:

- local pairwise prediction improved slightly
- global drift did not
- this lowers the priority of further tiny yaw sweeps compared with uncertainty calibration and a filter-backed backend test

### 11.2 Uncertainty ablation

Test whether learned uncertainty is actually calibrated and useful.

Minimal ablation set:

1. no uncertainty weighting
2. uncertainty used only in the loss
3. uncertainty used in both fusion and loss
4. per-axis uncertainty instead of one scalar

Success criterion:

- lower RTE without hurting ATE
- less regression under yaw-only distribution shift

Observed first result:

- per-axis uncertainty reduced `RTE` from `0.063275` to `0.058201`
- `ATE` remained slightly above the best baseline at `0.176479`

Interpretation:

- the uncertainty signal is helping
- the next likely gain is to pair it with a better temporal integration backend rather than only more curriculum tuning

Observed backend result:

- on `fusion_stage15_geom`, the Kalman backend improved `RTE` but hurt `ATE`
- on `fusion_stage15_geom_axisunc`, the Kalman backend improved both relative to that model's direct composition

Updated interpretation:

- backend smoothing is useful, but it depends on the quality and structure of the learned uncertainty
- the next iteration should tune the process/measurement balance on the per-axis uncertainty model rather than applying the backend blindly to older checkpoints

Uncertainty ablation result:

- `loss only` gave the best direct `RTE`, but also the worst `ATE`
- the current best structured option remains `fusion + loss`

Updated next step:

- keep uncertainty-aware fusion
- do not keep the current consistency-loss formulation
- keep the branch-measurement EKF path
- if improved RTE is still needed, tune or learn the branch covariances/backend parameters rather than reverting to pure direct composition

### 11.3 Filter-backed fusion sanity check

The current trajectory is built by direct dead-reckoning of pairwise outputs. Add one estimator-backed comparison:

1. direct dead-reckoning
2. lightweight EKF-style composition using learned covariance

Success criterion:

- improved ATE with similar pairwise RTE

Interpretation:

- improvement would indicate that integration and confidence handling are a major part of the remaining drift

### 11.4 Translation growth deferred

Translation-only expansion already regressed:

- `fusion_stage17_trans_geom`: `ATE 0.201163`, `RTE 0.069800`

So translation growth is not the next step. It should be revisited only after:

- yaw-only expansion is stabilized
- uncertainty handling is better calibrated
- the filter-backed comparison is complete

### 11.5 What is not prioritized now

The following are intentionally deferred:

- larger backbones
- deeper sequence models
- full continual-learning loops
- large dataset scaling before the stable motion envelope is understood

The present evidence supports a narrower conclusion: the key problem is robustness to motion-envelope shift, not raw model size.
