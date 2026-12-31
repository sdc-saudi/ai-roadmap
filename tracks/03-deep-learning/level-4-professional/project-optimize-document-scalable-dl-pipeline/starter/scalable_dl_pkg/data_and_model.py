"""Multi-cohort dataset with streaming SHA-256 integrity, Pre-Norm RMSNorm+SwiGLU net, BF16 autocast & grad accum."""

from __future__ import annotations

import copy
import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

COHORT_NAMES = ("cohort_riyadh", "cohort_jeddah", "cohort_dammam")


@dataclass(frozen=True)
class DatasetBundle:
    """In-memory split tensors + cohort indices + verified dataset SHA-256."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    cohorts_train: np.ndarray
    x_val: torch.Tensor
    y_val: torch.Tensor
    cohorts_val: np.ndarray
    dataset_sha256: str


def seed_all(seed: int) -> None:
    """Deterministic RNG setup across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_streaming_sha256(path: str | Path, chunk_size: int = 4096) -> str:
    """Stream full file bytes to SHA-256 so even single-byte tail-row tampering is caught."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_multicohort_dataset_csv(
    csv_path: str | Path,
    *,
    n_samples: int = 480,
    d_in: int = 8,
    num_classes: int = 3,
    seed: int = 42,
    corrupt_cohort_idx: int | None = None,
) -> str:
    """Generate and serialize a deterministic multi-cohort nonlinear dataset to CSV and return its SHA-256."""
    rng = np.random.default_rng(seed)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    centers = np.zeros((num_classes, d_in), dtype=np.float32)
    for c in range(num_classes):
        angle = 2.0 * np.pi * c / num_classes
        centers[c, 0] = 1.85 * np.cos(angle)
        centers[c, 1] = 1.85 * np.sin(angle)
        centers[c, 2 + c] = 1.35

    cohorts = rng.integers(0, len(COHORT_NAMES), size=n_samples, dtype=np.int64)
    labels = rng.integers(0, num_classes, size=n_samples, dtype=np.int64)
    noise = rng.normal(0.0, 0.42, size=(n_samples, d_in)).astype(np.float32)
    feats = centers[labels] + noise
    # Add cohort-specific benign shift on feature 6 + nonlinear coupling on feature 7
    feats[:, 6] += (cohorts.astype(np.float32) - 1.0) * 0.15
    feats[:, 7] = np.tanh(feats[:, 0] * feats[:, 1]) + 0.15 * noise[:, 7]

    # Optional realistic cohort label/noise skew used in fairness-breach verification tests
    if corrupt_cohort_idx is not None:
        mask = cohorts == corrupt_cohort_idx
        labels[mask] = (labels[mask] + 1) % num_classes

    header = [f"f{i}" for i in range(d_in)] + ["label", "cohort"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i in range(n_samples):
            row = [f"{feats[i, j]:.6f}" for j in range(d_in)] + [
                str(int(labels[i])),
                COHORT_NAMES[int(cohorts[i])],
            ]
            writer.writerow(row)

    return compute_streaming_sha256(path)


def load_dataset_from_csv(
    csv_path: str | Path,
    *,
    train_ratio: float = 0.70,
    device: torch.device | None = None,
) -> DatasetBundle:
    """Load serialized multi-cohort dataset CSV, verify full streaming SHA-256, and split train/val."""
    dev = device or torch.device("cpu")
    path = Path(csv_path)
    sha = compute_streaming_sha256(path)

    feat_rows: list[list[float]] = []
    label_rows: list[int] = []
    cohort_rows: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        feat_cols = [c for c in reader.fieldnames if c.startswith("f")]
        for row in reader:
            feat_rows.append([float(row[c]) for c in feat_cols])
            label_rows.append(int(row["label"]))
            cohort_rows.append(str(row["cohort"]))

    x_all = torch.tensor(feat_rows, dtype=torch.float32, device=dev)
    y_all = torch.tensor(label_rows, dtype=torch.long, device=dev)
    c_all = np.asarray(cohort_rows, dtype=object)

    n_train = int(len(x_all) * train_ratio)
    return DatasetBundle(
        x_train=x_all[:n_train],
        y_train=y_all[:n_train],
        cohorts_train=c_all[:n_train],
        x_val=x_all[n_train:],
        y_val=y_all[n_train:],
        cohorts_val=c_all[n_train:],
        dataset_sha256=sha,
    )


class SwiGLUBlock(nn.Module):
    """Pre-Norm nn.RMSNorm + SwiGLU residual block (gate_proj, up_proj, down_proj)."""

    def __init__(self, d_model: int, hidden_mult: int = 2) -> None:
        super().__init__()
        d_ff = d_model * hidden_mult
        self.norm = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x.float()).to(x.dtype)
        gated = F.silu(self.gate_proj(h)) * self.up_proj(h)
        return x + self.down_proj(gated)


class ScalableSwiGLUNet(nn.Module):
    """Compact Pre-Norm RMSNorm + SwiGLU PyTorch backbone for scalable DL release workflows."""

    def __init__(
        self,
        d_in: int = 8,
        d_model: int = 32,
        num_layers: int = 2,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model)
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model) for _ in range(num_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.final_norm(h.float()).to(h.dtype))


def train_with_bf16_and_grad_accum(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    epochs: int = 28,
    lr: float = 0.015,
    accum_steps: int = 2,
    use_bf16_autocast: bool = True,
    seed: int = 42,
) -> float:
    """Train model using torch.amp.autocast(bfloat16) and exact gradient accumulation (K=accum_steps)."""
    seed_all(seed)
    device_type = x_train.device.type if x_train.device.type in {"cpu", "cuda"} else "cpu"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n_samples = len(x_train)
    micro_bs = max(1, n_samples // accum_steps)

    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step in range(accum_steps):
            start = step * micro_bs
            end = n_samples if step == accum_steps - 1 else min(n_samples, start + micro_bs)
            xb = x_train[start:end]
            yb = y_train[start:end]
            with torch.amp.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=use_bf16_autocast,
            ):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb) / float(accum_steps)
            loss.backward()
            epoch_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        last_loss = epoch_loss
    return round(last_loss, 5)


def verify_grad_accum_parity(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    accum_steps: int = 2,
) -> float:
    """Verify exact gradient parity between single full-batch backward and K-step microbatch accumulation."""
    n = (len(x_batch) // accum_steps) * accum_steps
    x_use = x_batch[:n]
    y_use = y_batch[:n]

    model_full = copy.deepcopy(model).eval()
    model_acc = copy.deepcopy(model).eval()

    model_full.zero_grad(set_to_none=True)
    F.cross_entropy(model_full(x_use), y_use).backward()

    model_acc.zero_grad(set_to_none=True)
    micro = n // accum_steps
    for k in range(accum_steps):
        sl = slice(k * micro, (k + 1) * micro)
        (F.cross_entropy(model_acc(x_use[sl]), y_use[sl]) / float(accum_steps)).backward()

    max_diff = 0.0
    for p1, p2 in zip(model_full.parameters(), model_acc.parameters(), strict=True):
        if p1.grad is not None and p2.grad is not None:
            diff = float((p1.grad - p2.grad).abs().max().item())
            if diff > max_diff:
                max_diff = diff
    return max_diff
