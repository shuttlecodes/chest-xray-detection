from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from cxr.config import FINDINGS, SMALL_SIZE, VAL_FRACTION


class ChestXrays:
    def __init__(self, data_dir, budget):
        data_dir = Path(data_dir)
        if not (data_dir / "DONE").exists():
            raise FileNotFoundError(
                f"No data in {data_dir}. Run prepare_data.py first."
            )

        self.dir = data_dir
        self.budget = budget
        self.large = np.load(data_dir / "X_big.npy", mmap_mode="r")
        self.small = np.load(data_dir / "X_small.npy")

        meta = pd.read_csv(data_dir / "meta.csv")
        findings = meta["Finding Labels"].str.get_dummies("|")
        self.labels = findings.reindex(columns=FINDINGS, fill_value=0).to_numpy(
            np.float32
        )
        self.patients = meta["Patient ID"].to_numpy()

        readable = meta["ok"].to_numpy(bool)
        is_test = (meta["split"] == "test").to_numpy()
        self.trainval_idx = np.flatnonzero(~is_test & readable)
        self.test_idx = np.flatnonzero(is_test & readable)

        limit = budget.max_test_images
        if limit and limit < len(self.test_idx):
            rng = np.random.default_rng(2026)
            self.test_idx = np.sort(rng.choice(self.test_idx, limit, replace=False))

    @property
    def test_labels(self):
        return self.labels[self.test_idx]

    def split(self, seed):
        """Split the official training images by patient into train and validation."""
        idx = self.trainval_idx
        if self.budget.trainval_fraction < 1:
            patients = np.unique(self.patients[idx])
            n_keep = int(len(patients) * self.budget.trainval_fraction)
            keep = np.random.default_rng(seed).choice(patients, n_keep, replace=False)
            idx = idx[np.isin(self.patients[idx], keep)]

        splitter = GroupShuffleSplit(
            n_splits=1, test_size=VAL_FRACTION, random_state=seed
        )
        train, val = next(splitter.split(idx, groups=self.patients[idx]))
        train, val = np.sort(idx[train]), np.sort(idx[val])

        train_patients = set(self.patients[train])
        assert train_patients.isdisjoint(self.patients[val])
        assert train_patients.isdisjoint(self.patients[self.test_idx])
        return train, val

    def pixels(self, idx):
        """Flattened 64x64 images scaled to [0, 1]."""
        x = self.small[idx].reshape(len(idx), SMALL_SIZE**2).astype(np.float32)
        x /= 255.0
        return x


class PixelScaler:
    """Standardise each pixel with training-set statistics."""

    def fit(self, x):
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6
        return self

    def transform(self, x):
        """Works in place: the training matrix alone is over 1 GB."""
        x -= self.mean
        x /= self.std
        return x
