#!/usr/bin/env python3
"""Predict OursVehicles bucket cuboids from a segmentation checkpoint.

The script uses a ZPVehicles binary segmentation checkpoint to predict bucket
points on raw OursVehicles point clouds, fits an oriented cuboid to the
predicted bucket points, and compares the predicted 8 corners against the
manual *_pickcuboid.txt corners.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig, load_checkpoint


BOX_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit OursVehicles 8-corner cuboids from segmentation predictions."
    )
    parser.add_argument("--cfg", default="cfgs/zpvehicles/pointnext-s.yaml")
    parser.add_argument(
        "--checkpoint",
        default=(
            "log/zpvehicles/zpvehicles-train-pointnext-s-ngpus1-20260430-162011-"
            "ka8uwBZ3R2NtcxViDyDynQ/checkpoint/"
            "zpvehicles-train-pointnext-s-ngpus1-20260430-162011-ka8uwBZ3R2NtcxViDyDynQ_ckpt_best.pth"
        ),
    )
    parser.add_argument("--data-root", type=Path, default=Path("openpoints/dataset/OursVehicles"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/ours_cuboid_from_segmentation"))
    parser.add_argument("--sample", default="all", help="Sample folder name or 'all'.")
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--votes", type=int, default=32, help="Random inference batches per sample.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prob-threshold", type=float, default=0.70)
    parser.add_argument("--trim-percent", type=float, default=5.0)
    parser.add_argument("--max-fit-points", type=int, default=120000)
    parser.add_argument("--max-plot-points", type=int, default=120000)
    parser.add_argument("--iou-samples", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def iter_samples(data_root: Path, sample: str) -> list[Path]:
    if sample != "all":
        folder = data_root / sample
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        return [folder]
    return sorted(path for path in data_root.iterdir() if path.is_dir())


def stable_sample_seed(base_seed: int, name: str) -> int:
    value = base_seed
    for byte in name.encode("utf-8"):
        value = (value * 131 + byte) % (2**32 - 1)
    return value


def find_named_or_first(folder: Path, suffix: str) -> Path:
    preferred = folder / f"{folder.name}{suffix}"
    if preferred.exists():
        return preferred
    matches = sorted(folder.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"{folder}: no *{suffix} file found")
    return matches[0]


def read_ply_xyz(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        vertex_count = None
        properties: list[tuple[str, str]] = []
        fmt = None
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"{path}: missing end_header")
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element vertex "):
                vertex_count = int(line.split()[-1])
            elif line.startswith("property "):
                parts = line.split()
                if len(parts) >= 3:
                    properties.append((parts[1], parts[2]))
            elif line == "end_header":
                break

        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: only binary_little_endian PLY is supported, got {fmt}")
        if vertex_count is None:
            raise ValueError(f"{path}: missing vertex count")
        if len(properties) < 3:
            raise ValueError(f"{path}: expected at least x/y/z properties")
        if any(kind != "float" for kind, _ in properties):
            raise ValueError(f"{path}: expected float properties, got {properties}")

        raw_points = np.fromfile(fh, dtype="<f4", count=vertex_count * len(properties))

    if raw_points.size != vertex_count * len(properties):
        raise ValueError(f"{path}: file ended before all vertices were read")
    return raw_points.reshape(vertex_count, len(properties))[:, :3].astype(np.float32, copy=False)


def read_corners(path: Path) -> np.ndarray:
    corners = np.loadtxt(path, delimiter=",", dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
    if corners.shape != (8, 3):
        raise ValueError(f"{path}: expected 8 cuboid corners, got {corners.shape}")
    return corners


def normalize_pos(pos: np.ndarray) -> np.ndarray:
    pos = pos.astype(np.float32, copy=True)
    pos -= pos.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pos, axis=1))
    if scale > 0:
        pos /= scale
    return pos


def predict_bucket_points(
    model: torch.nn.Module,
    xyz: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    num_points: int,
    votes: int,
    batch_size: int,
    prob_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bucket_points = []
    bucket_probs = []
    sampled_points = []
    sampled_labels = []

    num_available = len(xyz)
    replace = num_available < num_points
    vote_id = 0
    while vote_id < votes:
        current_batch = min(batch_size, votes - vote_id)
        choices = [
            rng.choice(num_available, size=num_points, replace=replace)
            for _ in range(current_batch)
        ]
        original = np.stack([xyz[idx] for idx in choices], axis=0)
        normalized = np.stack([normalize_pos(points) for points in original], axis=0)
        batch = {
            "pos": torch.from_numpy(normalized).to(device),
            "x": torch.from_numpy(normalized).to(device).transpose(1, 2).contiguous(),
        }

        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

        for points, prob in zip(original, probs):
            pred = prob >= prob_threshold
            sampled_points.append(points)
            sampled_labels.append(pred.astype(np.int8))
            if np.any(pred):
                bucket_points.append(points[pred])
                bucket_probs.append(prob[pred])
        vote_id += current_batch

    if bucket_points:
        bucket_points_array = np.concatenate(bucket_points, axis=0).astype(np.float64)
        bucket_probs_array = np.concatenate(bucket_probs, axis=0).astype(np.float64)
    else:
        bucket_points_array = np.empty((0, 3), dtype=np.float64)
        bucket_probs_array = np.empty((0,), dtype=np.float64)
    sampled_points_array = np.concatenate(sampled_points, axis=0).astype(np.float64)
    sampled_labels_array = np.concatenate(sampled_labels, axis=0).astype(np.int8)
    return bucket_points_array, bucket_probs_array, np.column_stack([sampled_points_array, sampled_labels_array])


def fit_oriented_box(
    points: np.ndarray,
    rng: np.random.Generator,
    trim_percent: float,
    max_fit_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(points) < 32:
        raise ValueError(f"not enough predicted bucket points to fit a box: {len(points)}")
    fit_points = points
    if len(fit_points) > max_fit_points:
        idx = rng.choice(len(fit_points), size=max_fit_points, replace=False)
        fit_points = fit_points[idx]

    center0 = np.median(fit_points, axis=0)
    cov = np.cov((fit_points - center0).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1.0

    local = (fit_points - center0) @ axes
    low = np.percentile(local, trim_percent, axis=0)
    high = np.percentile(local, 100.0 - trim_percent, axis=0)
    center_local = 0.5 * (low + high)
    center = center0 + center_local @ axes.T
    extents = high - low

    corners = corners_from_center_axes_extents(center, axes, extents)
    return corners, center, axes, extents


def corners_from_center_axes_extents(center: np.ndarray, axes: np.ndarray, extents: np.ndarray) -> np.ndarray:
    half = 0.5 * extents
    signs = np.asarray(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [-1, 1, -1],
            [1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [-1, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.float64,
    )
    return center + (signs * half) @ axes.T


def ordered_box_from_pick_corners(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axes = np.stack(
        [
            corners[1] - corners[0],
            corners[2] - corners[0],
            corners[4] - corners[0],
        ],
        axis=1,
    )
    extents = np.linalg.norm(axes, axis=0)
    basis = axes / extents.reshape(1, 3)
    center = corners[0] + 0.5 * np.sum(axes, axis=1)
    ordered = corners_from_center_axes_extents(center, basis, extents)
    return ordered, center, basis


def box_volume(corners: np.ndarray) -> float:
    axes = np.stack(
        [
            corners[1] - corners[0],
            corners[2] - corners[0],
            corners[4] - corners[0],
        ],
        axis=1,
    )
    return float(abs(np.linalg.det(axes)))


def match_corner_error(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    distances = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(distances)
    matched = distances[row_ind, col_ind]
    chamfer = 0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean())
    return float(matched.mean()), float(matched.max()), float(chamfer)


def match_axis_angles(pred_axes: np.ndarray, gt_axes: np.ndarray) -> tuple[float, float]:
    affinity = np.abs(pred_axes.T @ gt_axes)
    row_ind, col_ind = linear_sum_assignment(-affinity)
    cos_values = np.clip(affinity[row_ind, col_ind], 0.0, 1.0)
    angles = np.degrees(np.arccos(cos_values))
    return float(angles.mean()), float(angles.max())


def points_inside_ordered_box(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    axes = np.stack(
        [
            corners[1] - corners[0],
            corners[2] - corners[0],
            corners[4] - corners[0],
        ],
        axis=1,
    )
    uvw = (points - corners[0]) @ np.linalg.inv(axes).T
    return np.all((uvw >= -1e-9) & (uvw <= 1.0 + 1e-9), axis=1)


def monte_carlo_iou(pred: np.ndarray, gt: np.ndarray, rng: np.random.Generator, samples: int) -> float:
    all_corners = np.vstack([pred, gt])
    low = all_corners.min(axis=0)
    high = all_corners.max(axis=0)
    random_points = rng.uniform(low=low, high=high, size=(samples, 3))
    in_pred = points_inside_ordered_box(random_points, pred)
    in_gt = points_inside_ordered_box(random_points, gt)
    union = np.sum(in_pred | in_gt)
    if union == 0:
        return 0.0
    return float(np.sum(in_pred & in_gt) / union)


def set_equal_aspect(ax, x: np.ndarray, y: np.ndarray) -> None:
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    xmid = 0.5 * (xmin + xmax)
    ymid = 0.5 * (ymin + ymax)
    radius = 0.5 * max(xmax - xmin, ymax - ymin)
    if radius <= 0:
        radius = 1.0
    ax.set_xlim(xmid - radius, xmid + radius)
    ax.set_ylim(ymid - radius, ymid + radius)
    ax.set_aspect("equal", adjustable="box")


def draw_box(ax, corners: np.ndarray, dims: tuple[int, int], color: str, label: str | None = None) -> None:
    for edge_id, (start, end) in enumerate(BOX_EDGES):
        ax.plot(
            [corners[start, dims[0]], corners[end, dims[0]]],
            [corners[start, dims[1]], corners[end, dims[1]]],
            color=color,
            linewidth=1.4,
            alpha=0.95,
            label=label if edge_id == 0 else None,
        )


def render_sample(
    sample: str,
    xyz: np.ndarray,
    sampled_with_labels: np.ndarray,
    pred_corners: np.ndarray,
    gt_corners: np.ndarray,
    out_path: Path,
    rng: np.random.Generator,
    max_plot_points: int,
    title: str,
) -> None:
    sampled_xyz = sampled_with_labels[:, :3]
    sampled_pred = sampled_with_labels[:, 3].astype(bool)
    bg = sampled_xyz[~sampled_pred]
    fg = sampled_xyz[sampled_pred]
    if len(bg) > max_plot_points:
        bg = bg[rng.choice(len(bg), size=max_plot_points, replace=False)]
    if len(fg) > max_plot_points:
        fg = fg[rng.choice(len(fg), size=max_plot_points, replace=False)]

    projections = [
        ((0, 1), "XY top view", "X", "Y"),
        ((0, 2), "XZ side view", "X", "Z"),
        ((1, 2), "YZ front view", "Y", "Z"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=160)
    fig.suptitle(title, fontsize=11)

    for ax, (dims, subtitle, xlabel, ylabel) in zip(axes, projections):
        if len(bg):
            ax.scatter(bg[:, dims[0]], bg[:, dims[1]], s=0.12, c="#6b7280", alpha=0.10, linewidths=0)
        if len(fg):
            ax.scatter(fg[:, dims[0]], fg[:, dims[1]], s=0.35, c="#dc2626", alpha=0.82, linewidths=0)
        draw_box(ax, gt_corners, dims, "#2563eb", "manual cuboid")
        draw_box(ax, pred_corners, dims, "#16a34a", "pred cuboid")
        ax.set_title(subtitle)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.3, alpha=0.35)
        set_equal_aspect(ax, xyz[:, dims[0]], xyz[:, dims[1]])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def write_corners(path: Path, corners: np.ndarray) -> None:
    np.savetxt(path, corners, delimiter=",", fmt="%.6f")


def write_summary(rows: Iterable[dict[str, object]], out_dir: Path) -> None:
    fieldnames = [
        "sample",
        "points",
        "sampled_points",
        "pred_bucket_points",
        "pred_bucket_ratio",
        "corner_mean_error",
        "corner_max_error",
        "corner_chamfer",
        "center_error",
        "size_mae",
        "size_mape",
        "axis_mean_angle_deg",
        "axis_max_angle_deg",
        "pred_volume",
        "gt_volume",
        "volume_ratio",
        "obb_iou_mc",
        "pred_corners",
        "manual_corners",
        "visualization",
    ]
    with (out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_sample(
    folder: Path,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, object]:
    sample_rng = np.random.default_rng(stable_sample_seed(args.seed, folder.name))
    ply_path = find_named_or_first(folder, ".ply")
    corner_path = find_named_or_first(folder, "_pickcuboid.txt")
    xyz = read_ply_xyz(ply_path)
    manual_raw = read_corners(corner_path)
    manual_corners, manual_center, manual_axes = ordered_box_from_pick_corners(manual_raw)

    bucket_points, bucket_probs, sampled_with_labels = predict_bucket_points(
        model=model,
        xyz=xyz,
        rng=sample_rng,
        device=device,
        num_points=args.num_points,
        votes=args.votes,
        batch_size=args.batch_size,
        prob_threshold=args.prob_threshold,
    )
    pred_corners, pred_center, pred_axes, pred_extents = fit_oriented_box(
        bucket_points,
        rng=sample_rng,
        trim_percent=args.trim_percent,
        max_fit_points=args.max_fit_points,
    )
    manual_extents = np.asarray(
        [
            np.linalg.norm(manual_raw[1] - manual_raw[0]),
            np.linalg.norm(manual_raw[2] - manual_raw[0]),
            np.linalg.norm(manual_raw[4] - manual_raw[0]),
        ],
        dtype=np.float64,
    )
    corner_mean, corner_max, corner_chamfer = match_corner_error(pred_corners, manual_corners)
    axis_mean_angle, axis_max_angle = match_axis_angles(pred_axes, manual_axes)
    size_pred = np.sort(pred_extents)
    size_gt = np.sort(manual_extents)
    size_abs = np.abs(size_pred - size_gt)
    pred_volume = box_volume(pred_corners)
    gt_volume = box_volume(manual_corners)
    obb_iou = monte_carlo_iou(pred_corners, manual_corners, sample_rng, args.iou_samples)

    pred_corner_path = args.out_dir / f"{folder.name}_pred_corners.txt"
    write_corners(pred_corner_path, pred_corners)
    manual_corner_path = args.out_dir / f"{folder.name}_manual_corners_ordered.txt"
    write_corners(manual_corner_path, manual_corners)
    visualization_path = args.out_dir / f"{folder.name}_cuboid_compare.png"
    title = (
        f"{folder.name} | corner_mean={corner_mean:.1f} center={np.linalg.norm(pred_center - manual_center):.1f} "
        f"IoU={obb_iou:.3f} bucket={len(bucket_points):,}/{len(sampled_with_labels):,}"
    )
    render_sample(
        sample=folder.name,
        xyz=xyz,
        sampled_with_labels=sampled_with_labels,
        pred_corners=pred_corners,
        gt_corners=manual_corners,
        out_path=visualization_path,
        rng=sample_rng,
        max_plot_points=args.max_plot_points,
        title=title,
    )

    row = {
        "sample": folder.name,
        "points": int(len(xyz)),
        "sampled_points": int(len(sampled_with_labels)),
        "pred_bucket_points": int(len(bucket_points)),
        "pred_bucket_ratio": float(len(bucket_points) / max(1, len(sampled_with_labels))),
        "corner_mean_error": corner_mean,
        "corner_max_error": corner_max,
        "corner_chamfer": corner_chamfer,
        "center_error": float(np.linalg.norm(pred_center - manual_center)),
        "size_mae": float(size_abs.mean()),
        "size_mape": float(np.mean(size_abs / np.maximum(size_gt, 1e-9))),
        "axis_mean_angle_deg": axis_mean_angle,
        "axis_max_angle_deg": axis_max_angle,
        "pred_volume": pred_volume,
        "gt_volume": gt_volume,
        "volume_ratio": float(pred_volume / gt_volume) if gt_volume > 0 else 0.0,
        "obb_iou_mc": obb_iou,
        "pred_corners": str(pred_corner_path),
        "manual_corners": str(manual_corner_path),
        "visualization": str(visualization_path),
    }
    with (args.out_dir / f"{folder.name}_metrics.json").open("w") as fh:
        json.dump(row, fh, indent=2)
    return row


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg.model).to(device).eval()
    load_checkpoint(model, pretrained_path=args.checkpoint)

    rows = []
    for folder in iter_samples(args.data_root, args.sample):
        row = evaluate_sample(folder, model, device, args)
        rows.append(row)
        print(
            f"{row['sample']}: corner_mean={row['corner_mean_error']:.1f}, "
            f"center={row['center_error']:.1f}, iou={row['obb_iou_mc']:.3f}, "
            f"bucket_ratio={row['pred_bucket_ratio']:.3f}"
        )

    write_summary(rows, args.out_dir)
    print(f"summary: {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
