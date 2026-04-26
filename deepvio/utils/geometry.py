from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(position: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    t[:3, 3] = position
    return t


def relative_pose(pose_a: np.ndarray, pose_b: np.ndarray) -> np.ndarray:
    rel = np.linalg.inv(pose_a) @ pose_b
    trans = rel[:3, 3]
    rotvec = Rotation.from_matrix(rel[:3, :3]).as_rotvec()
    return np.concatenate([trans, rotvec]).astype(np.float32)


def integrate_relative_poses(relative: np.ndarray) -> np.ndarray:
    poses = [np.eye(4, dtype=np.float64)]
    cur = poses[0]
    for delta in relative:
        step = pose_matrix(delta[:3], delta[3:])
        cur = cur @ step
        poses.append(cur.copy())
    return np.stack(poses)


def kalman_filter_relative_poses(
    relative: np.ndarray,
    logvar: np.ndarray | None,
    process_var: np.ndarray | None = None,
) -> np.ndarray:
    if len(relative) == 0:
        return relative.copy()
    if process_var is None:
        process_var = np.array([2e-4, 2e-4, 2e-4, 5e-5, 5e-5, 5e-5], dtype=np.float64)
    else:
        process_var = np.asarray(process_var, dtype=np.float64)

    if logvar is None:
        meas_var = np.full_like(relative, 1e-3, dtype=np.float64)
    else:
        logvar = np.asarray(logvar, dtype=np.float64)
        if logvar.shape[1] == 2:
            meas_var = np.concatenate(
                [
                    np.repeat(np.exp(logvar[:, 0:1]), 3, axis=1),
                    np.repeat(np.exp(logvar[:, 1:2]), 3, axis=1),
                ],
                axis=1,
            )
        else:
            meas_var = np.exp(logvar)
        meas_var = np.clip(meas_var, 1e-6, 1e1)

    filtered = np.zeros_like(relative, dtype=np.float64)
    x = relative[0].astype(np.float64).copy()
    p = meas_var[0].copy()
    filtered[0] = x

    for idx in range(1, len(relative)):
        z = relative[idx].astype(np.float64)
        p = p + process_var
        r = meas_var[idx]
        k = p / (p + r + 1e-9)
        x = x + k * (z - x)
        p = (1.0 - k) * p
        filtered[idx] = x

    return filtered.astype(np.float32)


def branch_ekf_relative_poses(
    visual_pose: np.ndarray,
    visual_logvar: np.ndarray | None,
    imu_pose: np.ndarray,
    imu_logvar: np.ndarray | None,
    content: np.ndarray | None = None,
    process_var: np.ndarray | None = None,
    content_scale: float = 0.0,
    content_floor: float = 0.15,
) -> np.ndarray:
    if len(visual_pose) == 0:
        return visual_pose.copy()
    if process_var is None:
        process_var = np.array([2e-4, 2e-4, 2e-4, 5e-5, 5e-5, 5e-5], dtype=np.float64)
    else:
        process_var = np.asarray(process_var, dtype=np.float64)

    def expand_logvar(logvar: np.ndarray | None, default: float) -> np.ndarray:
        if logvar is None:
            return np.full_like(visual_pose, default, dtype=np.float64)
        logvar = np.asarray(logvar, dtype=np.float64)
        if logvar.shape[1] == 2:
            out = np.concatenate(
                [
                    np.repeat(np.exp(logvar[:, 0:1]), 3, axis=1),
                    np.repeat(np.exp(logvar[:, 1:2]), 3, axis=1),
                ],
                axis=1,
            )
        else:
            out = np.exp(logvar)
        return np.clip(out, 1e-6, 1e1)

    rv = expand_logvar(visual_logvar, 2e-3)
    ri = expand_logvar(imu_logvar, 2e-3)

    if content is not None and content_scale > 0.0:
        content = np.asarray(content, dtype=np.float64).reshape(-1, 1)
        content = np.clip(content, content_floor, 1.0)
        inflation = 1.0 + content_scale * (1.0 - content)
        rv = rv * inflation

    fused = np.zeros_like(visual_pose, dtype=np.float64)
    x = imu_pose[0].astype(np.float64)
    p = ri[0] + process_var
    z = visual_pose[0].astype(np.float64)
    k = p / (p + rv[0] + 1e-9)
    x = x + k * (z - x)
    p = (1.0 - k) * p
    fused[0] = x

    for idx in range(1, len(visual_pose)):
        x = imu_pose[idx].astype(np.float64)
        p = ri[idx] + process_var
        z = visual_pose[idx].astype(np.float64)
        k = p / (p + rv[idx] + 1e-9)
        x = x + k * (z - x)
        p = (1.0 - k) * p
        fused[idx] = x

    return fused.astype(np.float32)


def umeyama_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = src_c.T @ dst_c / len(src)
    u, _, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        s[-1, -1] = -1
    r = u @ s @ vt
    return (src_c @ r) + dst_mean


def ate_rmse(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
    pred_aligned = umeyama_align(pred_xyz, gt_xyz)
    return float(np.sqrt(np.mean(np.sum((pred_aligned - gt_xyz) ** 2, axis=1))))


def rte_rmse(pred_delta: np.ndarray, gt_delta: np.ndarray) -> float:
    err = pred_delta[:, :3] - gt_delta[:, :3]
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
