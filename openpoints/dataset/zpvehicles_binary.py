from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .build import DATASETS


@DATASETS.register_module()
class ZPVehiclesBinary(Dataset):
    """Simple NPZ dataset for bucket vs non-bucket segmentation.

    Directory layout:
        data_root/
          samples/*.npz
          splits/train.txt
          splits/val.txt
          splits/test.txt

    Each NPZ file stores:
        pos: [N, 3]
        x:   [N, 3]
        y:   [N]
    """

    classes = ["non_bucket", "bucket"]
    num_classes = 2
    gravity_dim = 2

    def __init__(
        self,
        data_root,
        split="train",
        num_points=4096,
        normalize=True,
        transform=None,
        **kwargs,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.num_points = int(num_points)
        self.normalize = normalize
        self.transform = transform

        split_name = "val" if split == "test" and not (self.data_root / "splits" / "test.txt").exists() else split
        split_file = self.data_root / "splits" / f"{split_name}.txt"
        if not split_file.exists():
            raise FileNotFoundError(split_file)

        with split_file.open("r") as fh:
            self.sample_names = [line.strip() for line in fh if line.strip()]
        self.sample_paths = [self.data_root / "samples" / f"{name}.npz" for name in self.sample_names]

        missing = [str(path) for path in self.sample_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing NPZ samples: {missing[:5]}")

        self.num_per_class = self._count_labels()

    def __len__(self):
        return len(self.sample_paths)

    def _count_labels(self):
        counts = np.zeros(self.num_classes, dtype=np.int64)
        for path in self.sample_paths:
            with np.load(path) as data:
                labels = data["y"].astype(np.int64)
            counts += np.bincount(labels, minlength=self.num_classes)[: self.num_classes]
        return counts

    def _sample_indices(self, num_available, idx):
        replace = num_available < self.num_points
        if self.split == "train":
            return np.random.choice(num_available, self.num_points, replace=replace)

        rng = np.random.default_rng(idx)
        return rng.choice(num_available, self.num_points, replace=replace)

    def _normalize_pos(self, pos):
        pos = pos - pos.mean(axis=0, keepdims=True)
        scale = np.max(np.linalg.norm(pos, axis=1))
        if scale > 0:
            pos = pos / scale
        return pos

    def __getitem__(self, idx):
        path = self.sample_paths[idx]
        with np.load(path) as data:
            pos = data["pos"].astype(np.float32)
            x = data["x"].astype(np.float32)
            y = data["y"].astype(np.int64)

        choice = self._sample_indices(len(pos), idx)
        pos = pos[choice]
        x = x[choice]
        y = y[choice]

        if self.normalize:
            pos = self._normalize_pos(pos)
            x = pos.copy()

        data = {
            "pos": pos,
            "x": x,
            "y": y,
        }
        if self.transform is not None:
            data = self.transform(data)
        return data
