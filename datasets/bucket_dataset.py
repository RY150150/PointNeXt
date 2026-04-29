import json, os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class BucketDataset(Dataset):
    """Bucket segmentation dataset.

    Returns dict with:
        pos: FloatTensor [N,3]
        x: FloatTensor [N,F] (optional)
        y: LongTensor [N]
        boundary: LongTensor [N] (optional)
        meta: dict
        sample_id: str
    """
    class_names = ["bottom", "left_side", "right_side", "front_panel", "rear_panel", "noise"]
    num_classes = 6
    ignore_index = -1

    def __init__(self, data_root='data/bucket_sim', split='train', num_points=8192,
                 normalize=True, use_geometry_features=True, use_boundary=False,
                 random_sample=True):
        self.root = Path(data_root)
        self.split = split
        self.num_points = int(num_points)
        self.normalize = normalize
        self.use_geometry_features = use_geometry_features
        self.use_boundary = use_boundary
        self.random_sample = random_sample
        self.points_dir = self.root / split / 'points'
        self.meta_dir = self.root / split / 'meta'
        if not self.points_dir.exists():
            raise FileNotFoundError(f'Missing points dir: {self.points_dir}')
        self.files = sorted(self.points_dir.glob('*.npz'))
        if len(self.files) == 0:
            raise RuntimeError(f'No npz files found under {self.points_dir}')

    def __len__(self):
        return len(self.files)

    def _resample(self, n):
        if n >= self.num_points:
            return np.random.choice(n, self.num_points, replace=False if self.random_sample else False)
        extra = np.random.choice(n, self.num_points - n, replace=True)
        return np.concatenate([np.arange(n), extra], 0)

    def __getitem__(self, idx):
        fp = self.files[idx]
        data = np.load(fp, allow_pickle=True)
        points = data['points'].astype(np.float32)
        labels = data['labels'].astype(np.int64)
        feats = data['features'].astype(np.float32) if ('features' in data and self.use_geometry_features) else None
        boundary = data['boundary'].astype(np.int64) if ('boundary' in data and self.use_boundary) else None
        if points.shape[0] < 16:
            raise ValueError(f'Insufficient points in {fp}: {points.shape[0]}')
        sel = self._resample(points.shape[0])
        points, labels = points[sel], labels[sel]
        if feats is not None: feats = feats[sel]
        if boundary is not None: boundary = boundary[sel]
        if self.normalize:
            c = points.mean(0, keepdims=True)
            points = points - c
            m = np.linalg.norm(points, axis=1).max()
            if m > 1e-6: points = points / m
        meta_path = self.meta_dir / f'{fp.stem}.json'
        meta = {}
        if meta_path.exists():
            with open(meta_path, 'r') as f: meta = json.load(f)
        out = {
            'pos': torch.from_numpy(points),
            'y': torch.from_numpy(labels),
            'sample_id': fp.stem,
            'meta': meta,
        }
        out['x'] = torch.from_numpy(feats) if feats is not None else torch.empty((points.shape[0], 0), dtype=torch.float32)
        if boundary is not None:
            out['boundary'] = torch.from_numpy(boundary)
        return out
