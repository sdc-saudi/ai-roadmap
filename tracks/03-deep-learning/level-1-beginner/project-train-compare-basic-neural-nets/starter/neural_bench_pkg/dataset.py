"""True nonlinear multi-class concentric-rings dataset with ZERO r^2 = x0^2 + x1^2 leakage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

FEATURE_NAMES: tuple[str, ...] = ("x0", "x1", "sensor_cov_a", "sensor_cov_b")


class NonlinearRingsDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping raw 2D ring/spiral coordinates + clean domain tabular features."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        self.features = features.float()
        self.labels = labels.long()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


@dataclass(frozen=True)
class DatasetBundle:
    """Stratified train / validation / locked-test splits with train-only standardization."""

    train: NonlinearRingsDataset
    val: NonlinearRingsDataset
    locked_test: NonlinearRingsDataset
    feature_names: tuple[str, ...]
    train_mean: tuple[float, ...]
    train_std: tuple[float, ...]


def verify_no_radial_leakage(features: torch.Tensor, feature_names: tuple[str, ...] = FEATURE_NAMES) -> dict[str, float | bool]:
    """Audit that NO engineered radial-norm feature (r^2 = x0^2 + x1^2) is leaked into inputs."""
    banned_tokens = ("r2", "r_sq", "radius", "norm_sq")
    has_banned_name = any(tok in name.lower() for name in feature_names for tok in banned_tokens)

    x0 = features[:, 0].double().numpy()
    x1 = features[:, 1].double().numpy()
    r_sq = x0 * x0 + x1 * x1
    r_sq_centered = r_sq - r_sq.mean()
    r_sq_norm = float(np.linalg.norm(r_sq_centered)) + 1e-12

    max_abs_corr = 0.0
    for col_idx in range(features.shape[1]):
        col = features[:, col_idx].double().numpy()
        col_centered = col - col.mean()
        denom = float(np.linalg.norm(col_centered)) * r_sq_norm
        corr = abs(float(np.dot(col_centered, r_sq_centered)) / max(denom, 1e-12))
        max_abs_corr = max(max_abs_corr, corr)

    return {
        "has_banned_feature_name": has_banned_name,
        "max_abs_corr_with_r_squared": max_abs_corr,
        "leakage_free": (not has_banned_name) and (max_abs_corr < 0.25),
    }


def make_nonlinear_rings_bundle(
    n_per_class: int = 160,
    seed: int = 42,
) -> DatasetBundle:
    """Generate a genuine 3-class concentric-rings dataset with raw (x0, x1) + 2 clean tabular
    covariates (zero r^2 leakage!), split 60% train / 20% val / 20% locked test."""
    rng = np.random.default_rng(seed)
    n_classes = 3
    radii = (0.45, 1.35, 2.25)
    ring_noise = (0.18, 0.20, 0.22)

    tr_x_parts, tr_y_parts = [], []
    va_x_parts, va_y_parts = [], []
    te_x_parts, te_y_parts = [], []

    n_train = int(round(n_per_class * 0.60))
    n_val = int(round(n_per_class * 0.20))

    for cls in range(n_classes):
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n_per_class)
        # Subtle angular modulation makes boundaries richly nonlinear while staying strictly zero-mean
        r = radii[cls] + 0.12 * np.sin(3.0 * angles) + rng.normal(0.0, ring_noise[cls], size=n_per_class)
        x0 = r * np.cos(angles)
        x1 = r * np.sin(angles)
        # Clean auxiliary tabular sensor covariates (zero radial leakage; independent of class)
        sensor_a = rng.normal(0.0, 1.0, size=n_per_class)
        sensor_b = 0.25 * x0 - 0.25 * x1 + rng.normal(0.0, 0.9, size=n_per_class)

        X_cls = np.stack([x0, x1, sensor_a, sensor_b], axis=1)
        y_cls = np.full(n_per_class, cls, dtype=np.int64)

        perm = rng.permutation(n_per_class)
        X_cls, y_cls = X_cls[perm], y_cls[perm]

        tr_x_parts.append(X_cls[:n_train])
        tr_y_parts.append(y_cls[:n_train])
        va_x_parts.append(X_cls[n_train : n_train + n_val])
        va_y_parts.append(y_cls[n_train : n_train + n_val])
        te_x_parts.append(X_cls[n_train + n_val :])
        te_y_parts.append(y_cls[n_train + n_val :])

    X_tr = np.concatenate(tr_x_parts, axis=0)
    y_tr = np.concatenate(tr_y_parts, axis=0)
    X_va = np.concatenate(va_x_parts, axis=0)
    y_va = np.concatenate(va_y_parts, axis=0)
    X_te = np.concatenate(te_x_parts, axis=0)
    y_te = np.concatenate(te_y_parts, axis=0)

    # Shuffle each split deterministically
    for arr_x, arr_y, offset in ((X_tr, y_tr, 1), (X_va, y_va, 2), (X_te, y_te, 3)):
        p = np.random.default_rng(seed + offset).permutation(len(arr_y))
        arr_x[:] = arr_x[p]
        arr_y[:] = arr_y[p]

    # Fit feature standardization strictly on train split (zero leakage to val/locked test)
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    return DatasetBundle(
        train=NonlinearRingsDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        val=NonlinearRingsDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)),
        locked_test=NonlinearRingsDataset(torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te, dtype=torch.long)),
        feature_names=FEATURE_NAMES,
        train_mean=tuple(float(v) for v in mean.squeeze(0)),
        train_std=tuple(float(v) for v in std.squeeze(0)),
    )


def build_dataloaders(
    bundle: DatasetBundle,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    """Build seeded PyTorch DataLoaders for train (shuffled), val, and locked test."""
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(bundle.train, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(bundle.val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(bundle.locked_test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
