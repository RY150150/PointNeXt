#!/usr/bin/env python3
"""Visualize binary segmentation predictions on NPZ datasets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig, load_checkpoint


LABEL_COLORS = {
    0: "#9ca3af",  # gray
    1: "#dc2626",  # red
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize binary segmentation predictions.")
    parser.add_argument("--cfg", default="cfgs/zpvehicles/pointnext-s.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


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


def sample_names(data_root: Path, split: str) -> list[str]:
    split_file = data_root / "splits" / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(split_file)
    with split_file.open("r") as fh:
        return [line.strip() for line in fh if line.strip()]


def normalize_pos(pos: np.ndarray) -> np.ndarray:
    pos = pos - pos.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pos, axis=1))
    if scale > 0:
        pos = pos / scale
    return pos.astype(np.float32)


def deterministic_choice(num_available: int, num_points: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    replace = num_available < num_points
    return rng.choice(num_available, size=num_points, replace=replace)


def infer_sample(model, npz_path: Path, num_points: int, seed: int, device: torch.device):
    with np.load(npz_path) as data:
        pos = data["pos"].astype(np.float32)
        y = data["y"].astype(np.int64)

    idx = deterministic_choice(len(pos), num_points, seed)
    pos = pos[idx]
    y = y[idx]
    pos = normalize_pos(pos)
    x = pos.copy()

    batch = {
        "pos": torch.from_numpy(pos[None]).to(device),
        "x": torch.from_numpy(x[None]).to(device).transpose(1, 2).contiguous(),
    }
    with torch.no_grad():
        logits = model(batch)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int64)
    return pos, y, pred


def compute_iou(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    ious = []
    for cls in (0, 1):
        inter = np.sum((gt == cls) & (pred == cls))
        union = np.sum((gt == cls) | (pred == cls))
        ious.append(float(inter / union) if union > 0 else 1.0)
    return ious[0], ious[1]


def draw_label_scatter(ax, pos: np.ndarray, labels: np.ndarray, dims: tuple[int, int], title: str) -> None:
    for cls in (0, 1):
        mask = labels == cls
        if not np.any(mask):
            continue
        ax.scatter(
            pos[mask, dims[0]],
            pos[mask, dims[1]],
            s=0.8,
            c=LABEL_COLORS[cls],
            alpha=0.85,
            linewidths=0,
        )
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.35)
    set_equal_aspect(ax, pos[:, dims[0]], pos[:, dims[1]])


def render_sample(sample: str, pos: np.ndarray, gt: np.ndarray, pred: np.ndarray, out_path: Path) -> dict[str, object]:
    projections = [
        ((0, 1), "XY"),
        ((0, 2), "XZ"),
        ((1, 2), "YZ"),
    ]
    iou0, iou1 = compute_iou(gt, pred)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=160)
    fig.suptitle(f"{sample} | IoU(non_bucket)={iou0:.2f} IoU(bucket)={iou1:.2f}", fontsize=13)

    for col, (dims, name) in enumerate(projections):
        draw_label_scatter(axes[0, col], pos, gt, dims, f"GT {name}")
        draw_label_scatter(axes[1, col], pos, pred, dims, f"Pred {name}")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)
    return {
        "sample": sample,
        "iou_non_bucket": iou0,
        "iou_bucket": iou1,
        "output": str(out_path),
    }


def write_summary(rows: list[dict[str, object]], out_dir: Path) -> None:
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample", "iou_non_bucket", "iou_bucket", "output"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg.model).to(device).eval()
    load_checkpoint(model, pretrained_path=args.checkpoint)

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample in sample_names(data_root, args.split):
        npz_path = data_root / "samples" / f"{sample}.npz"
        pos, gt, pred = infer_sample(
            model=model,
            npz_path=npz_path,
            num_points=args.num_points,
            seed=args.seed + abs(hash(sample)) % 100000,
            device=device,
        )
        out_path = out_dir / f"{sample}_pred.png"
        row = render_sample(sample, pos, gt, pred, out_path)
        rows.append(row)
        print(f"wrote {out_path}")

    write_summary(rows, out_dir)
    print(f"visualized {len(rows)} samples -> {out_dir}")


if __name__ == "__main__":
    main()
