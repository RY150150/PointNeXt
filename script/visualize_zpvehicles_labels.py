#!/usr/bin/env python3
"""Visualize ZPVehicles Fence_truck point labels in 2D projections."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABEL_COLORS: Dict[int, str] = {
    0: "#dc2626",
    1: "#f59e0b",
    2: "#475569",
    3: "#1d4ed8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize ZPVehicles point labels.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("openpoints/dataset/ZPVehicles/Fence_truck"),
        help="Fence_truck sample root.",
    )
    parser.add_argument(
        "--sample",
        default="all",
        help="Sample id to visualize, or 'all'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=6,
        help="Number of samples to render when sample=all.",
    )
    parser.add_argument(
        "--max-points-per-label",
        type=int,
        default=35000,
        help="Maximum number of points to plot per label.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for downsampling.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to DATA_ROOT/visualizations.",
    )
    parser.add_argument(
        "--focus-label",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="Highlight one label and fade the others.",
    )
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


def sample_files(data_root: Path, sample: str, limit: int) -> List[Path]:
    if sample != "all":
        path = data_root / sample / "labeled_3D.txt"
        if not path.exists():
            raise FileNotFoundError(path)
        return [path]
    files = sorted(data_root.glob("*/labeled_3D.txt"))
    return files[:limit]


def load_labeled_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xyz = []
    labels = []
    with path.open("r", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 4:
                continue
            xyz.append([float(parts[0]), float(parts[1]), float(parts[2])])
            labels.append(int(parts[3]))
    if not xyz:
        raise ValueError(f"{path}: no labeled rows found")
    return np.asarray(xyz, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def choose_indices(indices: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    return rng.choice(indices, size=limit, replace=False)


def render_sample(
    path: Path,
    out_dir: Path,
    max_points_per_label: int,
    rng: np.random.Generator,
    focus_label: int | None,
) -> Dict[str, object]:
    xyz, labels = load_labeled_points(path)
    counts = Counter(labels.tolist())
    projections = [
        ((0, 1), "XY top view", "X", "Y"),
        ((0, 2), "XZ side view", "X", "Z"),
        ((1, 2), "YZ front view", "Y", "Z"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=160)
    fig.suptitle(
        f"{path.parent.name} | points={len(labels):,} | labels={dict(sorted(counts.items()))}",
        fontsize=12,
    )

    handles = []
    legend_labels = []
    for label in sorted(counts):
        idx = choose_indices(np.flatnonzero(labels == label), max_points_per_label, rng)
        color = LABEL_COLORS.get(label, "#111827")
        is_focus = focus_label is None or label == focus_label
        point_size = 0.65 if is_focus else 0.10
        alpha = 0.92 if is_focus else 0.06
        for ax, (dims, title, xlabel, ylabel) in zip(axes, projections):
            sc = ax.scatter(
                xyz[idx, dims[0]],
                xyz[idx, dims[1]],
                s=point_size,
                c=color,
                alpha=alpha,
                linewidths=0,
            )
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, linewidth=0.3, alpha=0.35)
            set_equal_aspect(ax, xyz[:, dims[0]], xyz[:, dims[1]])
        handles.append(sc)
        legend_labels.append(f"label {label} ({counts[label]:,})")

    fig.legend(handles, legend_labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    suffix = f"_focus{focus_label}" if focus_label is not None else ""
    out_path = out_dir / f"{path.parent.name}_labels{suffix}.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "sample": path.parent.name,
        "points": int(len(labels)),
        "label_0": int(counts.get(0, 0)),
        "label_1": int(counts.get(1, 0)),
        "label_2": int(counts.get(2, 0)),
        "label_3": int(counts.get(3, 0)),
        "output": str(out_path),
    }


def write_summary(out_dir: Path, rows: Sequence[Dict[str, object]]) -> None:
    csv_path = out_dir / "summary.csv"
    fieldnames = ["sample", "points", "label_0", "label_1", "label_2", "label_3", "output"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or (args.data_root / "visualizations")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    for path in sample_files(args.data_root, args.sample, args.limit):
        row = render_sample(path, out_dir, args.max_points_per_label, rng, args.focus_label)
        rows.append(row)
        print(f"wrote {row['output']}")

    write_summary(out_dir, rows)
    print(f"visualized {len(rows)} sample(s)")


if __name__ == "__main__":
    main()
