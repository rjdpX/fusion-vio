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
