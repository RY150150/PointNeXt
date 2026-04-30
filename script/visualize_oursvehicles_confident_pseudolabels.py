#!/usr/bin/env python3
"""Preview conservative pseudo labels from OursVehicles cuboid corners.

Labels used only for visualization:
  1: confident bucket surface
  0: confident non-bucket
 -1: ignored / uncertain, not drawn by default
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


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


@dataclass(frozen=True)
class BoxGeometry:
    corners: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    inv_axes: np.ndarray
    normals: np.ndarray
    axis_lengths: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize confident bucket-surface pseudo labels for OursVehicles."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("openpoints/dataset/OursVehicles"),
        help="Raw OursVehicles root containing sample folders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/ours_confident_pseudolabels"),
        help="Directory for projection images and summary.csv.",
    )
    parser.add_argument("--sample", default="all", help="Sample folder name or 'all'.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for plotting downsample.")
    parser.add_argument(
        "--thickness-scale",
        type=float,
        default=4.0,
        help="Surface thickness = local median NN distance times this scale.",
    )
    parser.add_argument("--min-thickness", type=float, default=20.0)
    parser.add_argument("--max-thickness", type=float, default=90.0)
    parser.add_argument(
        "--bg-margin",
        type=float,
        default=160.0,
        help="Points outside the cuboid by at least this distance are confident background.",
    )
    parser.add_argument(
        "--max-background",
        type=int,
        default=140000,
        help="Maximum confident background points to draw per sample.",
    )
    parser.add_argument(
        "--max-bucket",
        type=int,
        default=100000,
        help="Maximum confident bucket points to draw per sample.",
    )
    parser.add_argument(
        "--draw-ignore-faint",
        action="store_true",
        help="Also draw ignored points very faintly for context.",
    )
    parser.add_argument(
        "--max-ignore",
        type=int,
        default=70000,
        help="Maximum ignored points to draw when --draw-ignore-faint is enabled.",
    )
    parser.add_argument(
        "--auto-relax",
        action="store_true",
        help="Increase surface thickness per sample when too many points are ignored.",
    )
    parser.add_argument(
        "--target-ignore-ratio",
        type=float,
        default=0.08,
        help="Auto-relax until ignored points are below this ratio, if possible.",
    )
    parser.add_argument(
        "--relax-step",
        type=float,
        default=10.0,
        help="Thickness step used by --auto-relax.",
    )
    parser.add_argument(
        "--relax-max-thickness",
        type=float,
        default=90.0,
        help="Maximum thickness allowed by --auto-relax.",
    )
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


def make_box(corners: np.ndarray) -> BoxGeometry:
    origin = corners[0]
    axes = np.stack(
        [
            corners[1] - corners[0],
            corners[2] - corners[0],
            corners[4] - corners[0],
        ],
        axis=1,
    )
    axis_lengths = np.linalg.norm(axes, axis=0)
    if np.min(axis_lengths) <= 1e-6:
        raise ValueError("cuboid has a near-zero edge")
    inv_axes = np.linalg.inv(axes)

    a0, a1, a2 = axes[:, 0], axes[:, 1], axes[:, 2]
    normals = np.stack(
        [
            unit(np.cross(a1, a2)),
            unit(np.cross(a0, a2)),
            unit(np.cross(a0, a1)),
        ],
        axis=0,
    )
    return BoxGeometry(corners, origin, axes, inv_axes, normals, axis_lengths)


def unit(vec: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vec)
    if length <= 1e-12:
        raise ValueError("cannot normalize zero vector")
    return vec / length


def local_coordinates(xyz: np.ndarray, box: BoxGeometry) -> np.ndarray:
    return (xyz.astype(np.float64) - box.origin) @ box.inv_axes.T


def local_margin(distance: float, box: BoxGeometry) -> np.ndarray:
    return distance / box.axis_lengths


def face_distances(xyz: np.ndarray, box: BoxGeometry) -> np.ndarray:
    rel0 = xyz.astype(np.float64) - box.origin
    points_on_high_faces = box.origin + box.axes.T
    dists = []
    for axis_id in range(3):
        normal = box.normals[axis_id]
        dists.append(np.abs(rel0 @ normal))
        dists.append(np.abs((xyz.astype(np.float64) - points_on_high_faces[axis_id]) @ normal))
    return np.min(np.stack(dists, axis=1), axis=1)


def estimate_surface_thickness(
    xyz: np.ndarray,
    uvw: np.ndarray,
    box: BoxGeometry,
    rng: np.random.Generator,
    scale: float,
    min_thickness: float,
    max_thickness: float,
) -> float:
    near_margin = local_margin(max_thickness * 2.0, box)
    near_box = np.all((uvw >= -near_margin) & (uvw <= 1.0 + near_margin), axis=1)
    near_idx = np.flatnonzero(near_box)
    if len(near_idx) < 50:
        return float(np.clip(50.0, min_thickness, max_thickness))
    if len(near_idx) > 30000:
        near_idx = rng.choice(near_idx, size=30000, replace=False)

    dists, _ = cKDTree(xyz[near_idx].astype(np.float64)).query(xyz[near_idx].astype(np.float64), k=2)
    median_nn = float(np.median(dists[:, 1]))
    if not np.isfinite(median_nn) or median_nn <= 0:
        median_nn = 12.5
    return float(np.clip(median_nn * scale, min_thickness, max_thickness))


def make_confident_labels(
    xyz: np.ndarray,
    box: BoxGeometry,
    rng: np.random.Generator,
    thickness_scale: float,
    min_thickness: float,
    max_thickness: float,
    bg_margin: float,
    auto_relax: bool,
    target_ignore_ratio: float,
    relax_step: float,
    relax_max_thickness: float,
) -> tuple[np.ndarray, float]:
    uvw = local_coordinates(xyz, box)
    thickness = estimate_surface_thickness(
        xyz=xyz,
        uvw=uvw,
        box=box,
        rng=rng,
        scale=thickness_scale,
        min_thickness=min_thickness,
        max_thickness=max_thickness,
    )

    background_margin = local_margin(bg_margin, box)
    far_from_box = np.any((uvw < -background_margin) | (uvw > 1.0 + background_margin), axis=1)
    face_distance = face_distances(xyz, box)

    def label_with(surface_thickness: float) -> np.ndarray:
        surface_margin = local_margin(surface_thickness, box)
        inside_surface_band = np.all((uvw >= -surface_margin) & (uvw <= 1.0 + surface_margin), axis=1)
        close_to_face = face_distance <= surface_thickness
        candidate = inside_surface_band & close_to_face

        labels = np.full(len(xyz), -1, dtype=np.int8)
        labels[far_from_box] = 0
        labels[candidate] = 1
        return labels

    labels = label_with(thickness)
    if auto_relax:
        max_allowed = max(thickness, relax_max_thickness)
        while np.mean(labels == -1) > target_ignore_ratio and thickness + relax_step <= max_allowed:
            thickness += relax_step
            labels = label_with(thickness)
    return labels, thickness


def choose_indices(mask: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) <= limit:
        return idx
    return rng.choice(idx, size=limit, replace=False)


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


def draw_box(ax, corners: np.ndarray, dims: tuple[int, int]) -> None:
    for start, end in BOX_EDGES:
        ax.plot(
            [corners[start, dims[0]], corners[end, dims[0]]],
            [corners[start, dims[1]], corners[end, dims[1]]],
            color="#2563eb",
            linewidth=1.1,
            alpha=0.95,
        )


def plot_points(
    ax,
    xyz: np.ndarray,
    labels: np.ndarray,
    dims: tuple[int, int],
    rng: np.random.Generator,
    max_background: int,
    max_bucket: int,
    draw_ignore_faint: bool,
    max_ignore: int,
) -> None:
    if draw_ignore_faint:
        ignore_idx = choose_indices(labels == -1, max_ignore, rng)
        if len(ignore_idx):
            ax.scatter(
                xyz[ignore_idx, dims[0]],
                xyz[ignore_idx, dims[1]],
                s=0.10,
                c="#cbd5e1",
                alpha=0.03,
                linewidths=0,
            )

    bg_idx = choose_indices(labels == 0, max_background, rng)
    if len(bg_idx):
        ax.scatter(
            xyz[bg_idx, dims[0]],
            xyz[bg_idx, dims[1]],
            s=0.14,
            c="#6b7280",
            alpha=0.12,
            linewidths=0,
        )

    bucket_idx = choose_indices(labels == 1, max_bucket, rng)
    if len(bucket_idx):
        ax.scatter(
            xyz[bucket_idx, dims[0]],
            xyz[bucket_idx, dims[1]],
            s=0.38,
            c="#dc2626",
            alpha=0.88,
            linewidths=0,
        )


def render_sample(
    folder: Path,
    out_dir: Path,
    rng: np.random.Generator,
    thickness_scale: float,
    min_thickness: float,
    max_thickness: float,
    bg_margin: float,
    max_background: int,
    max_bucket: int,
    draw_ignore_faint: bool,
    max_ignore: int,
    auto_relax: bool,
    target_ignore_ratio: float,
    relax_step: float,
    relax_max_thickness: float,
) -> dict[str, object]:
    ply_path = find_named_or_first(folder, ".ply")
    corner_path = find_named_or_first(folder, "_pickcuboid.txt")
    xyz = read_ply_xyz(ply_path)
    corners = read_corners(corner_path)
    box = make_box(corners)
    labels, thickness = make_confident_labels(
        xyz,
        box,
        rng,
        thickness_scale,
        min_thickness,
        max_thickness,
        bg_margin,
        auto_relax,
        target_ignore_ratio,
        relax_step,
        relax_max_thickness,
    )

    bucket_count = int(np.sum(labels == 1))
    background_count = int(np.sum(labels == 0))
    ignore_count = int(np.sum(labels == -1))

    projections = [
        ((0, 1), "XY top view", "X", "Y"),
        ((0, 2), "XZ side view", "X", "Z"),
        ((1, 2), "YZ front view", "Y", "Z"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=160)
    fig.suptitle(
        (
            f"{folder.name} | points={len(xyz):,} | bucket={bucket_count:,} "
            f"background={background_count:,} ignore={ignore_count:,} "
            f"thickness={thickness:.1f}"
        ),
        fontsize=12,
    )

    for ax, (dims, title, xlabel, ylabel) in zip(axes, projections):
        plot_points(
            ax,
            xyz,
            labels,
            dims,
            rng,
            max_background,
            max_bucket,
            draw_ignore_faint,
            max_ignore,
        )
        draw_box(ax, corners, dims)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.3, alpha=0.35)
        set_equal_aspect(ax, xyz[:, dims[0]], xyz[:, dims[1]])

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="confident non-bucket", markerfacecolor="#6b7280", markersize=5),
        plt.Line2D([0], [0], marker="o", color="w", label="confident bucket surface", markerfacecolor="#dc2626", markersize=5),
        plt.Line2D([0], [0], color="#2563eb", label="8-corner cuboid", linewidth=1.2),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    out_path = out_dir / f"{folder.name}_confident_pseudolabels.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "sample": folder.name,
        "points": int(len(xyz)),
        "bucket": bucket_count,
        "background": background_count,
        "ignore": ignore_count,
        "bucket_ratio": bucket_count / len(xyz),
        "background_ratio": background_count / len(xyz),
        "ignore_ratio": ignore_count / len(xyz),
        "thickness": thickness,
        "ply": str(ply_path),
        "cuboid": str(corner_path),
        "output": str(out_path),
    }


def write_summary(rows: Iterable[dict[str, object]], out_dir: Path) -> None:
    fieldnames = [
        "sample",
        "points",
        "bucket",
        "background",
        "ignore",
        "bucket_ratio",
        "background_ratio",
        "ignore_ratio",
        "thickness",
        "ply",
        "cuboid",
        "output",
    ]
    with (out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    for folder in iter_samples(args.data_root, args.sample):
        row = render_sample(
            folder=folder,
            out_dir=args.out_dir,
            rng=rng,
            thickness_scale=args.thickness_scale,
            min_thickness=args.min_thickness,
            max_thickness=args.max_thickness,
            bg_margin=args.bg_margin,
            max_background=args.max_background,
            max_bucket=args.max_bucket,
            draw_ignore_faint=args.draw_ignore_faint,
            max_ignore=args.max_ignore,
            auto_relax=args.auto_relax,
            target_ignore_ratio=args.target_ignore_ratio,
            relax_step=args.relax_step,
            relax_max_thickness=args.relax_max_thickness,
        )
        rows.append(row)
        print(
            f"wrote {row['output']} | bucket={row['bucket']:,} "
            f"background={row['background']:,} ignore={row['ignore']:,}"
        )

    write_summary(rows, args.out_dir)
    print(f"summary: {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
