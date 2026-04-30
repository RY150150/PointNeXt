#!/usr/bin/env python3
"""Visualize OursVehicles point clouds with manual cuboids only."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
    parser = argparse.ArgumentParser(description="Visualize raw OursVehicles samples without prediction colors.")
    parser.add_argument("--data-root", type=Path, default=Path("openpoints/dataset/OursVehicles"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/oursvehicles_plain_visualization"))
    parser.add_argument("--sample", default="all", help="Sample folder name or 'all'.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-points", type=int, default=160000)
    parser.add_argument("--point-size", type=float, default=0.12)
    parser.add_argument("--point-alpha", type=float, default=0.16)
    return parser.parse_args()


def iter_samples(data_root: Path, sample: str) -> list[Path]:
    if sample != "all":
        path = data_root / sample
        if not path.is_dir():
            raise FileNotFoundError(path)
        return [path]
    return sorted(path for path in data_root.iterdir() if path.is_dir())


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
        if any(kind != "float" for kind, _name in properties):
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


def draw_box(ax, corners: np.ndarray, dims: tuple[int, int], color: str = "#2563eb") -> None:
    for start, end in BOX_EDGES:
        ax.plot(
            [corners[start, dims[0]], corners[end, dims[0]]],
            [corners[start, dims[1]], corners[end, dims[1]]],
            color=color,
            linewidth=1.4,
            alpha=0.98,
        )


def set_equal_aspect(ax, values_x: np.ndarray, values_y: np.ndarray) -> None:
    xmin, xmax = float(np.min(values_x)), float(np.max(values_x))
    ymin, ymax = float(np.min(values_y)), float(np.max(values_y))
    xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    radius = 0.52 * max(xmax - xmin, ymax - ymin)
    if radius <= 0:
        radius = 1.0
    ax.set_xlim(xmid - radius, xmid + radius)
    ax.set_ylim(ymid - radius, ymid + radius)
    ax.set_aspect("equal", adjustable="box")


def render_sample(
    sample: str,
    xyz: np.ndarray,
    corners: np.ndarray,
    out_path: Path,
    rng: np.random.Generator,
    max_points: int,
    point_size: float,
    point_alpha: float,
) -> None:
    draw_xyz = xyz
    if len(draw_xyz) > max_points:
        draw_xyz = draw_xyz[rng.choice(len(draw_xyz), size=max_points, replace=False)]

    projections = [
        ((0, 1), "XY top view", "X", "Y"),
        ((0, 2), "XZ side view", "X", "Z"),
        ((1, 2), "YZ front view", "Y", "Z"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=170)
    fig.suptitle(f"{sample} | raw point cloud + manual cuboid", fontsize=11)

    for ax, (dims, title, xlabel, ylabel) in zip(axes, projections):
        ax.scatter(
            draw_xyz[:, dims[0]],
            draw_xyz[:, dims[1]],
            s=point_size,
            c="#4b5563",
            alpha=point_alpha,
            linewidths=0,
        )
        draw_box(ax, corners, dims)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.3, alpha=0.35)
        set_equal_aspect(ax, xyz[:, dims[0]], xyz[:, dims[1]])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(args.seed)
    for folder in iter_samples(args.data_root, args.sample):
        ply_path = find_named_or_first(folder, ".ply")
        corner_path = find_named_or_first(folder, "_pickcuboid.txt")
        xyz = read_ply_xyz(ply_path)
        corners = read_corners(corner_path)
        out_path = args.out_dir / f"{folder.name}_plain.png"
        render_sample(
            folder.name,
            xyz,
            corners,
            out_path,
            rng,
            args.max_points,
            args.point_size,
            args.point_alpha,
        )
        rows.append(
            {
                "sample": folder.name,
                "points": len(xyz),
                "ply": str(ply_path),
                "cuboid": str(corner_path),
                "visualization": str(out_path),
            }
        )
        print(f"{folder.name}: {out_path}")

    with (args.out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample", "points", "ply", "cuboid", "visualization"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
