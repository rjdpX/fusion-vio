from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from deepvio.config import load_config
from deepvio.data.dataset import VIODataset
from deepvio.models.networks import build_model
from deepvio.utils.geometry import integrate_relative_poses
from deepvio.utils.misc import setup_torch


def parse_run_spec(spec: str) -> tuple[str, str, str]:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid run spec: {spec!r}. Expected label:config:checkpoint")
    return parts[0], parts[1], parts[2]


def strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def pose_from_output(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    return output["pose"] if isinstance(output, dict) else output


def group_indices_by_seq(dataset: VIODataset) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(dataset.rows):
        grouped[str(row["seq_dir"])].append(idx)
    return dict(grouped)


@torch.no_grad()
def predict_sequence(
    cfg_path: str,
    checkpoint_path: str,
    split: str,
    seq_name: str | None,
) -> tuple[str, np.ndarray, np.ndarray]:
    cfg = load_config(cfg_path)
    setup_torch(bool(cfg["training"].get("tf32", True)))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    dataset = VIODataset(cfg["data"]["root"], split, cfg["data"]["image_size"], cfg["data"]["imu_window"])
    grouped = group_indices_by_seq(dataset)
    seq_paths = sorted(grouped)
    if not seq_paths:
        raise RuntimeError(f"No sequences found in {cfg['data']['root']}/{split}")

    if seq_name is None:
        seq_path = seq_paths[0]
    else:
        matches = [p for p in seq_paths if Path(p).name == seq_name]
        if not matches:
            raise ValueError(f"Sequence {seq_name!r} not found under {cfg['data']['root']}/{split}")
        seq_path = matches[0]

    model = build_model(
        cfg["mode"],
        int(cfg["model"]["hidden_dim"]),
        float(cfg["model"]["dropout"]),
        bool(cfg["model"].get("pretrained_visual", False)),
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(strip_compile_prefix(ckpt["model"]), strict=True)
    model.eval()

    pred_delta = []
    gt_delta = []
    for idx in grouped[seq_path]:
        batch = dataset[idx]
        tensor_batch = {
            "image0": batch["image0"].unsqueeze(0).to(device),
            "image1": batch["image1"].unsqueeze(0).to(device),
            "imu": batch["imu"].unsqueeze(0).to(device),
        }
        pred = pose_from_output(model(tensor_batch)).squeeze(0).detach().cpu().numpy()
        gt = batch["target"].numpy()
        pred_delta.append(pred)
        gt_delta.append(gt)

    return Path(seq_path).name, np.stack(pred_delta), np.stack(gt_delta)


def plot_tracking(
    seq_name: str,
    gt_delta: np.ndarray,
    runs: list[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    gt_pose = integrate_relative_poses(gt_delta)
    gt_xyz = gt_pose[:, :3, 3]

    fig = plt.figure(figsize=(15, 10))
    ax3d = fig.add_subplot(221, projection="3d")
    ax_xy = fig.add_subplot(222)
    ax_err = fig.add_subplot(223)
    ax_step = fig.add_subplot(224)

    ax3d.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], color="black", linewidth=2.5, label="ground truth")
    ax_xy.plot(gt_xyz[:, 0], gt_xyz[:, 1], color="black", linewidth=2.5, label="ground truth")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for color, (label, pred_delta) in zip(colors, runs):
        pred_pose = integrate_relative_poses(pred_delta)
        pred_xyz = pred_pose[:, :3, 3]
        pos_err = np.linalg.norm(pred_xyz - gt_xyz, axis=1)
        step_err = np.linalg.norm(pred_delta[:, :3] - gt_delta[:, :3], axis=1)

        ax3d.plot(pred_xyz[:, 0], pred_xyz[:, 1], pred_xyz[:, 2], linewidth=2.0, color=color, label=label)
        ax_xy.plot(pred_xyz[:, 0], pred_xyz[:, 1], linewidth=2.0, color=color, label=label)
        ax_err.plot(np.arange(len(pos_err)), pos_err, linewidth=2.0, color=color, label=label)
        ax_step.plot(np.arange(len(step_err)), step_err, linewidth=2.0, color=color, label=label)

    ax3d.set_title(f"3D trajectory overlay: {seq_name}")
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.legend(loc="best")

    ax_xy.set_title("Top-down trajectory (x-y)")
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.axis("equal")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="best")

    ax_err.set_title("Position drift over dead-reckoned trajectory")
    ax_err.set_xlabel("pose index")
    ax_err.set_ylabel("||pred - gt|| [m]")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc="best")

    ax_step.set_title("Per-step translation error")
    ax_step.set_xlabel("pair index")
    ax_step.set_ylabel("translation error [m]")
    ax_step.grid(True, alpha=0.3)
    ax_step.legend(loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label:config:checkpoint")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seq", default=None, help="Sequence directory name, e.g. seq_0000")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    parsed = [parse_run_spec(spec) for spec in args.run]
    seq_name = None
    gt_delta = None
    run_data: list[tuple[str, np.ndarray]] = []
    for label, cfg_path, ckpt_path in parsed:
        current_seq, pred_delta, current_gt = predict_sequence(cfg_path, ckpt_path, args.split, args.seq)
        if seq_name is None:
            seq_name = current_seq
            gt_delta = current_gt
        else:
            if current_seq != seq_name:
                raise RuntimeError("All runs must resolve to the same sequence name")
            if not np.allclose(current_gt, gt_delta):
                raise RuntimeError("Ground truth mismatch across runs")
        run_data.append((label, pred_delta))

    assert seq_name is not None and gt_delta is not None
    plot_tracking(seq_name, gt_delta, run_data, Path(args.output))


if __name__ == "__main__":
    main()
