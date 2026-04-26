from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from deepvio.config import load_config
from deepvio.data.dataset import VIODataset
from deepvio.models.networks import build_model
from deepvio.utils.geometry import (
    ate_rmse,
    branch_ekf_relative_poses,
    integrate_relative_poses,
    kalman_filter_relative_poses,
    rte_rmse,
)
from deepvio.utils.misc import save_json, setup_torch


def strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def pose_from_output(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    return output["pose"] if isinstance(output, dict) else output


def logvar_from_output(output: torch.Tensor | dict[str, torch.Tensor]) -> np.ndarray | None:
    if isinstance(output, dict) and "logvar" in output:
        return output["logvar"].detach().cpu().numpy()
    return None


def np_from_output(output: dict[str, torch.Tensor], key: str) -> np.ndarray | None:
    if isinstance(output, dict) and key in output:
        return output[key].detach().cpu().numpy()
    return None


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--backend", choices=["direct", "kalman", "branch_ekf"], default="direct")
    parser.add_argument("--process-noise-scale", type=float, default=1.0)
    parser.add_argument("--content-scale", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_torch(bool(cfg["training"].get("tf32", True)))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    dataset = VIODataset(cfg["data"]["root"], args.split, cfg["data"]["image_size"], cfg["data"]["imu_window"])
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0) if args.num_workers is None else args.num_workers),
    )
    model = build_model(
        cfg["mode"],
        int(cfg["model"]["hidden_dim"]),
        float(cfg["model"]["dropout"]),
        bool(cfg["model"].get("pretrained_visual", False)),
        bool(cfg["model"].get("per_axis_uncertainty", False)),
        bool(cfg["model"].get("predict_uncertainty", True)),
        bool(cfg["model"].get("use_uncertainty_fusion", True)),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(strip_compile_prefix(ckpt["model"]), strict=True)
    model.eval()

    process_var = np.array([2e-4, 2e-4, 2e-4, 5e-5, 5e-5, 5e-5], dtype=np.float64) * float(args.process_noise_scale)

    by_seq: dict[str, dict[str, list[np.ndarray]]] = {}
    for batch in loader:
        tensor_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        output = model(tensor_batch)
        pred = pose_from_output(output).detach().cpu().numpy()
        logvar = logvar_from_output(output)
        gt = batch["target"].numpy()
        visual_pose = np_from_output(output, "visual_pose")
        visual_logvar = np_from_output(output, "visual_logvar")
        imu_pose = np_from_output(output, "imu_pose")
        imu_logvar = np_from_output(output, "imu_logvar")
        content = np_from_output(output, "content")
        if logvar is None:
            logvar_iter = [None] * len(pred)
        else:
            logvar_iter = list(logvar)
        vis_pose_iter = list(visual_pose) if visual_pose is not None else [None] * len(pred)
        vis_logvar_iter = list(visual_logvar) if visual_logvar is not None else [None] * len(pred)
        imu_pose_iter = list(imu_pose) if imu_pose is not None else [None] * len(pred)
        imu_logvar_iter = list(imu_logvar) if imu_logvar is not None else [None] * len(pred)
        content_iter = list(content) if content is not None else [None] * len(pred)
        for seq, p, lv, vp, vlv, ip, ilv, g in zip(
            batch["seq"], pred, logvar_iter, vis_pose_iter, vis_logvar_iter, imu_pose_iter, imu_logvar_iter, gt
        ):
            item = by_seq.setdefault(
                seq,
                {
                    "pred": [],
                    "gt": [],
                    "logvar": [],
                    "visual_pose": [],
                    "visual_logvar": [],
                    "imu_pose": [],
                    "imu_logvar": [],
                    "content": [],
                },
            )
            item["pred"].append(p)
            item["logvar"].append(lv)
            item["visual_pose"].append(vp)
            item["visual_logvar"].append(vlv)
            item["imu_pose"].append(ip)
            item["imu_logvar"].append(ilv)
            item["gt"].append(g)
        for seq, c in zip(batch["seq"], content_iter):
            by_seq[seq]["content"].append(c)

    out_dir = Path(cfg["output_dir"]) / cfg["experiment"] / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_metrics = {}
    all_pred_delta = []
    all_gt_delta = []
    for seq, values in by_seq.items():
        pred_delta = np.stack(values["pred"])
        if values["logvar"] and values["logvar"][0] is not None:
            pred_logvar = np.stack(values["logvar"])
        else:
            pred_logvar = None
        if args.backend == "kalman":
            pred_delta = kalman_filter_relative_poses(pred_delta, pred_logvar, process_var=process_var)
        elif args.backend == "branch_ekf":
            pred_delta = branch_ekf_relative_poses(
                np.stack(values["visual_pose"]),
                np.stack(values["visual_logvar"]) if values["visual_logvar"][0] is not None else None,
                np.stack(values["imu_pose"]),
                np.stack(values["imu_logvar"]) if values["imu_logvar"][0] is not None else None,
                np.stack(values["content"]) if values["content"][0] is not None else None,
                process_var=process_var,
                content_scale=float(args.content_scale),
            )
        gt_delta = np.stack(values["gt"])
        pred_poses = integrate_relative_poses(pred_delta)
        gt_poses = integrate_relative_poses(gt_delta)
        pred_xyz = pred_poses[:, :3, 3]
        gt_xyz = gt_poses[:, :3, 3]
        seq_metrics[Path(seq).name] = {
            "ate_rmse_m": ate_rmse(pred_xyz, gt_xyz),
            "rte_rmse_m": rte_rmse(pred_delta, gt_delta),
            "num_pairs": int(len(gt_delta)),
        }
        all_pred_delta.append(pred_delta)
        all_gt_delta.append(gt_delta)

    metrics = {
        "backend": args.backend,
        "process_noise_scale": float(args.process_noise_scale),
        "content_scale": float(args.content_scale),
        "ate_rmse_m": float(np.mean([m["ate_rmse_m"] for m in seq_metrics.values()])),
        "rte_rmse_m": float(np.mean([m["rte_rmse_m"] for m in seq_metrics.values()])),
        "num_pairs": int(sum(m["num_pairs"] for m in seq_metrics.values())),
        "sequences": seq_metrics,
    }
    save_json(out_dir / "metrics.json", metrics)
    flat_pred = np.concatenate(all_pred_delta, axis=0)
    flat_gt = np.concatenate(all_gt_delta, axis=0)
    pd.DataFrame(
        np.column_stack([flat_pred, flat_gt]),
        columns=[f"pred_{c}" for c in ["tx", "ty", "tz", "rx", "ry", "rz"]]
        + [f"gt_{c}" for c in ["tx", "ty", "tz", "rx", "ry", "rz"]],
    ).to_csv(out_dir / "relative_predictions.csv", index=False)

    first_seq = next(iter(by_seq.values()))
    pred_delta = np.stack(first_seq["pred"])
    if first_seq["logvar"] and first_seq["logvar"][0] is not None and args.backend == "kalman":
        pred_delta = kalman_filter_relative_poses(pred_delta, np.stack(first_seq["logvar"]), process_var=process_var)
    elif args.backend == "branch_ekf":
        pred_delta = branch_ekf_relative_poses(
            np.stack(first_seq["visual_pose"]),
            np.stack(first_seq["visual_logvar"]) if first_seq["visual_logvar"][0] is not None else None,
            np.stack(first_seq["imu_pose"]),
            np.stack(first_seq["imu_logvar"]) if first_seq["imu_logvar"][0] is not None else None,
            np.stack(first_seq["content"]) if first_seq["content"][0] is not None else None,
            process_var=process_var,
            content_scale=float(args.content_scale),
        )
    gt_delta = np.stack(first_seq["gt"])
    pred_xyz = integrate_relative_poses(pred_delta)[:, :3, 3]
    gt_xyz = integrate_relative_poses(gt_delta)[:, :3, 3]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], label="ground truth", linewidth=2)
    ax.plot(pred_xyz[:, 0], pred_xyz[:, 1], pred_xyz[:, 2], label="prediction", linewidth=2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    suffix = f"{args.backend}"
    if args.backend in {"kalman", "branch_ekf"}:
        suffix += f", qx{args.process_noise_scale:g}"
    if args.backend == "branch_ekf" and args.content_scale:
        suffix += f", cx{args.content_scale:g}"
    ax.set_title(f"{cfg['experiment']} {args.split} ({suffix}): ATE={metrics['ate_rmse_m']:.3f} m")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectory_3d.png", dpi=180)
    print(metrics)


if __name__ == "__main__":
    main()
