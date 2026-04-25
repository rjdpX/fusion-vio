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
from deepvio.utils.geometry import ate_rmse, integrate_relative_poses, rte_rmse
from deepvio.utils.misc import save_json, setup_torch


def strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def pose_from_output(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    return output["pose"] if isinstance(output, dict) else output


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_torch(bool(cfg["training"].get("tf32", True)))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    dataset = VIODataset(cfg["data"]["root"], args.split, cfg["data"]["image_size"], cfg["data"]["imu_window"])
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
    )
    model = build_model(
        cfg["mode"],
        int(cfg["model"]["hidden_dim"]),
        float(cfg["model"]["dropout"]),
        bool(cfg["model"].get("pretrained_visual", False)),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(strip_compile_prefix(ckpt["model"]), strict=True)
    model.eval()

    by_seq: dict[str, dict[str, list[np.ndarray]]] = {}
    for batch in loader:
        tensor_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        pred = pose_from_output(model(tensor_batch)).detach().cpu().numpy()
        gt = batch["target"].numpy()
        for seq, p, g in zip(batch["seq"], pred, gt):
            item = by_seq.setdefault(seq, {"pred": [], "gt": []})
            item["pred"].append(p)
            item["gt"].append(g)

    out_dir = Path(cfg["output_dir"]) / cfg["experiment"] / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_metrics = {}
    all_pred_delta = []
    all_gt_delta = []
    for seq, values in by_seq.items():
        pred_delta = np.stack(values["pred"])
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
    ax.set_title(f"{cfg['experiment']} {args.split}: ATE={metrics['ate_rmse_m']:.3f} m")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectory_3d.png", dpi=180)
    print(metrics)


if __name__ == "__main__":
    main()
