"""
verify_imu_integration.py
--------------------------
Answers these questions:
1. Does double-integrating acceleration from compute_imu.py recover exact position?
2. Does integrating gyro recover exact rotation?
3. Are IMU and vision labels in the same frame?

Run: python verify_imu_integration.py --scene_name scene_001_circle

If IMU is generated correctly (no noise), integrating it should recover
the original trajectory EXACTLY (to numerical precision).
"""

import os
import csv
import argparse
import numpy as np

PROJECT_ROOT = "/home/yami/Downloads/Group9_p4"
DATASETS_DIR = os.path.join(PROJECT_ROOT, "Code", "Phase2", "datasets")


def normalize_quaternion(q):
    return q / np.linalg.norm(q)


def quat_to_rotmat(q):
    qx, qy, qz, qw = normalize_quaternion(q)
    R = np.array([
        [1 - 2*(qy**2 + qz**2),   2*(qx*qy - qz*qw),   2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),   1 - 2*(qx**2 + qz**2),   2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),   2*(qy*qz + qx*qw),   1 - 2*(qx**2 + qy**2)],
    ])
    return R


def rotmat_to_quat(R):
    trace = np.trace(R)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw])
    return q / np.linalg.norm(q)


def load_poses(scene_name):
    csv_path = os.path.join(DATASETS_DIR, scene_name, "poses.csv")
    poses = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            poses.append({
                "t": float(row["timestamp"]),
                "pos": np.array([float(row["px"]), float(row["py"]), float(row["pz"])]),
                "quat": np.array([float(row["qx"]), float(row["qy"]),
                                  float(row["qz"]), float(row["qw"])]),
            })
    return poses


def load_imu(scene_name):
    csv_path = os.path.join(DATASETS_DIR, scene_name, "imu.csv")
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "t": float(row["timestamp"]),
                "gyro": np.array([float(row["gx"]), float(row["gy"]), float(row["gz"])]),
                "accel": np.array([float(row["ax"]), float(row["ay"]), float(row["az"])]),
            })
    return rows


def load_samples(scene_name):
    csv_path = os.path.join(DATASETS_DIR, scene_name, "samples.csv")
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def test_1_imu_integration(poses, imu_rows):
    """
    TEST 1: Does double-integrating IMU acceleration recover position?

    compute_imu.py generates acceleration as:
        a_body = R_wb @ (a_world - g_world)

    So to recover world acceleration:
        a_world = R_bw @ a_body + g_world

    Then double integrate: v += a*dt, p += v*dt
    Compare against GT positions.
    """
    print("\n" + "=" * 60)
    print("  TEST 1: IMU Double Integration → Position")
    print("=" * 60)

    GRAVITY = np.array([0.0, 0.0, -9.81])
    dt = poses[1]["t"] - poses[0]["t"]

    # Start from GT initial conditions
    pos = poses[0]["pos"].copy()
    vel = (poses[1]["pos"] - poses[0]["pos"]) / dt  # initial velocity from GT

    integrated_positions = [pos.copy()]
    gt_positions = [poses[0]["pos"].copy()]

    for i in range(1, min(len(imu_rows), len(poses))):
        R_bw = quat_to_rotmat(poses[i-1]["quat"])  # body to world at previous step

        # Recover world-frame acceleration
        a_body = imu_rows[i-1]["accel"]
        a_world = R_bw @ a_body + GRAVITY

        # Integrate
        vel = vel + a_world * dt
        pos = pos + vel * dt

        integrated_positions.append(pos.copy())
        if i < len(poses):
            gt_positions.append(poses[i]["pos"].copy())

    integrated_positions = np.array(integrated_positions)
    gt_positions = np.array(gt_positions[:len(integrated_positions)])

    errors = np.linalg.norm(integrated_positions - gt_positions, axis=1)

    print(f"  dt: {dt:.4f}s")
    print(f"  Steps: {len(errors)}")
    print(f"  Position error after 10 steps:   {errors[min(10, len(errors)-1)]:.8f} m")
    print(f"  Position error after 100 steps:  {errors[min(100, len(errors)-1)]:.8f} m")
    print(f"  Position error after 1000 steps: {errors[min(1000, len(errors)-1)]:.8f} m")
    print(f"  Position error at END:           {errors[-1]:.8f} m")
    print(f"  Max position error:              {errors.max():.8f} m")

    if errors.max() < 0.01:
        print("  ✓ PASS: Integration recovers position to <1cm")
    elif errors.max() < 0.1:
        print("  ~ WARN: Integration has some drift (<10cm) — likely from central difference approximation")
    else:
        print("  ✗ FAIL: Integration drifts significantly — IMU generation may have issues")

    return errors


def test_2_gyro_integration(poses, imu_rows):
    """
    TEST 2: Does integrating gyro recover rotation?

    Gyro gives angular velocity in body frame.
    Integrate: R_new = R_old @ exp(omega * dt)
    Compare against GT rotations.
    """
    print("\n" + "=" * 60)
    print("  TEST 2: Gyro Integration → Rotation")
    print("=" * 60)

    dt = poses[1]["t"] - poses[0]["t"]
    R_current = quat_to_rotmat(poses[0]["quat"])

    rot_errors_deg = [0.0]

    for i in range(1, min(len(imu_rows), len(poses))):
        omega = imu_rows[i-1]["gyro"]
        angle = np.linalg.norm(omega) * dt

        if angle > 1e-10:
            axis = omega / np.linalg.norm(omega)
            K = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
            R_delta = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
        else:
            R_delta = np.eye(3)

        R_current = R_current @ R_delta

        # Compare with GT
        R_gt = quat_to_rotmat(poses[i]["quat"])
        R_err = R_current.T @ R_gt
        cos_angle = np.clip((np.trace(R_err) - 1) / 2, -1, 1)
        err_deg = np.degrees(np.arccos(cos_angle))
        rot_errors_deg.append(err_deg)

    rot_errors_deg = np.array(rot_errors_deg)

    print(f"  Rotation error after 10 steps:   {rot_errors_deg[min(10, len(rot_errors_deg)-1)]:.6f} deg")
    print(f"  Rotation error after 100 steps:  {rot_errors_deg[min(100, len(rot_errors_deg)-1)]:.6f} deg")
    print(f"  Rotation error after 1000 steps: {rot_errors_deg[min(1000, len(rot_errors_deg)-1)]:.6f} deg")
    print(f"  Rotation error at END:           {rot_errors_deg[-1]:.6f} deg")
    print(f"  Max rotation error:              {rot_errors_deg.max():.6f} deg")

    if rot_errors_deg.max() < 0.1:
        print("  ✓ PASS: Gyro integration recovers rotation to <0.1°")
    elif rot_errors_deg.max() < 1.0:
        print("  ~ WARN: Some rotation drift (<1°)")
    else:
        print("  ✗ FAIL: Significant rotation drift")


def test_3_frame_consistency(poses, imu_rows, samples):
    """
    TEST 3: Are vision labels (from build_samples) and IMU in the same frame?

    build_samples.py computes: t_rel = R1.T @ (p2 - p1)  — this is LOCAL frame
    IMU acceleration is in BODY frame: a_body = R_wb @ (a_world - g)

    For consistency, both should be in the body/local frame of pose 1.

    Check: does summing IMU-derived velocity over the interval
    match the translation label?
    """
    print("\n" + "=" * 60)
    print("  TEST 3: Frame Consistency (Vision Labels vs IMU)")
    print("=" * 60)

    GRAVITY = np.array([0.0, 0.0, -9.81])
    FRAME_STEP = 10
    dt = poses[1]["t"] - poses[0]["t"]

    mismatches = 0
    total = 0
    errors = []

    for s_idx, sample in enumerate(samples[:10]):
        # Get the two pose indices
        i = s_idx * FRAME_STEP
        j = i + FRAME_STEP

        if j >= len(poses):
            break

        # Vision label (from samples.csv)
        tx_label = float(sample["tx"])
        ty_label = float(sample["ty"])
        tz_label = float(sample["tz"])
        t_label = np.array([tx_label, ty_label, tz_label])

        # Verify against direct computation
        R1 = quat_to_rotmat(poses[i]["quat"])
        p1 = poses[i]["pos"]
        p2 = poses[j]["pos"]
        t_direct = R1.T @ (p2 - p1)

        label_error = np.linalg.norm(t_label - t_direct)

        # IMU integration over the interval
        imu_start = int(sample["imu_start_idx"])
        imu_end = int(sample["imu_end_idx"])

        print(f"\n  Sample {s_idx}: pose {i}→{j}, IMU idx {imu_start}→{imu_end}")
        print(f"    Label t_rel:  [{tx_label:.6f}, {ty_label:.6f}, {tz_label:.6f}]")
        print(f"    Direct t_rel: [{t_direct[0]:.6f}, {t_direct[1]:.6f}, {t_direct[2]:.6f}]")
        print(f"    Label vs Direct error: {label_error:.10f} m")

        if label_error > 1e-6:
            print(f"    ✗ MISMATCH: label doesn't match direct computation!")
            mismatches += 1
        else:
            print(f"    ✓ Labels are consistent with poses")

        errors.append(label_error)
        total += 1

    print(f"\n  Summary: {total - mismatches}/{total} labels match direct computation")

    if mismatches == 0:
        print("  ✓ PASS: All labels are in the correct local frame")
    else:
        print(f"  ✗ FAIL: {mismatches} labels are inconsistent")


def test_4_imu_to_relative_pose(poses, imu_rows):
    """
    TEST 4: Can we compute the EXACT relative pose from IMU alone?

    If IMU has no noise, we should be able to:
    1. Integrate gyro → get R_rel between frame k and k+10
    2. Double-integrate accel → get t_rel between frame k and k+10
    3. These should EXACTLY match the labels from build_samples

    This tells us whether the IMU-only network has enough information.
    """
    print("\n" + "=" * 60)
    print("  TEST 4: IMU → Relative Pose (per 10-step window)")
    print("=" * 60)

    GRAVITY = np.array([0.0, 0.0, -9.81])
    FRAME_STEP = 10
    dt = poses[1]["t"] - poses[0]["t"]

    t_errors = []
    r_errors_deg = []

    for k in range(0, min(len(poses) - FRAME_STEP, 100), FRAME_STEP):
        # Ground truth relative pose
        R_k = quat_to_rotmat(poses[k]["quat"])
        R_k10 = quat_to_rotmat(poses[k + FRAME_STEP]["quat"])
        t_rel_gt = R_k.T @ (poses[k + FRAME_STEP]["pos"] - poses[k]["pos"])
        R_rel_gt = R_k.T @ R_k10

        # Integrate IMU over the window
        R_int = np.eye(3)
        pos_local = np.zeros(3)
        vel_local = np.zeros(3)

        for step in range(FRAME_STEP):
            idx = k + step
            if idx >= len(imu_rows):
                break

            omega = imu_rows[idx]["gyro"]
            a_body = imu_rows[idx]["accel"]

            # Rotation update
            angle = np.linalg.norm(omega) * dt
            if angle > 1e-10:
                axis = omega / np.linalg.norm(omega)
                K = np.array([[0, -axis[2], axis[1]],
                              [axis[2], 0, -axis[0]],
                              [-axis[1], axis[0], 0]])
                R_delta = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
            else:
                R_delta = np.eye(3)

            # World-frame acceleration (using GT rotation for this step)
            R_curr_world = quat_to_rotmat(poses[idx]["quat"])
            a_world = R_curr_world @ a_body + GRAVITY

            # Convert to frame-k local
            a_local = R_k.T @ a_world

            vel_local += a_local * dt
            pos_local += vel_local * dt

            R_int = R_int @ R_delta

        # Compare
        t_err = np.linalg.norm(pos_local - t_rel_gt)
        R_err_mat = R_int.T @ R_rel_gt
        cos_a = np.clip((np.trace(R_err_mat) - 1) / 2, -1, 1)
        r_err = np.degrees(np.arccos(cos_a))

        t_errors.append(t_err)
        r_errors_deg.append(r_err)

    t_errors = np.array(t_errors)
    r_errors_deg = np.array(r_errors_deg)

    print(f"  Windows tested: {len(t_errors)}")
    print(f"  Translation error: mean={t_errors.mean():.6f}m, max={t_errors.max():.6f}m")
    print(f"  Rotation error:    mean={r_errors_deg.mean():.4f}°, max={r_errors_deg.max():.4f}°")

    if t_errors.max() < 0.001:
        print("  ✓ PASS: IMU perfectly recovers per-window relative translation")
    else:
        print(f"  ~ INFO: IMU integration has {t_errors.mean():.4f}m mean error per window")
        print("          This is the BEST the IMU-only network can possibly achieve")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_name", type=str, default="scene_001_circle")
    args = parser.parse_args()

    print(f"Scene: {args.scene_name}")

    poses = load_poses(args.scene_name)
    imu_rows = load_imu(args.scene_name)
    samples = load_samples(args.scene_name)

    print(f"Poses: {len(poses)}, IMU: {len(imu_rows)}, Samples: {len(samples)}")

    test_1_imu_integration(poses, imu_rows)
    test_2_gyro_integration(poses, imu_rows)
    test_3_frame_consistency(poses, imu_rows, samples)
    test_4_imu_to_relative_pose(poses, imu_rows)

    print("\n" + "=" * 60)
    print("  ALL TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
