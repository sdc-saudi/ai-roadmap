"""Classical cv2 HOG+Morphology+LogReg baseline vs PyTorch transforms.v2 CNN + SafeTensors."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2

from .ingestion import CLASS_NAMES
from .schemas import CheckpointManifest, VisionQCConfig

cv2.setNumThreads(1)
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Model 1: Classical cv2 Morphological + HOG (2x2 L2-Hys) + LogisticRegression
# ---------------------------------------------------------------------------


def extract_classical_cv2_hog_features(images_u8: np.ndarray) -> np.ndarray:
    """Extract real ``cv2.HOGDescriptor`` (2x2 L2-Hys) + morphological contour stats."""
    hog = cv2.HOGDescriptor(
        _winSize=(32, 32),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    feats: list[np.ndarray] = []

    for rgb in images_u8:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.8)
        resized = cv2.resize(blurred, (32, 32), interpolation=cv2.INTER_AREA)
        hog_vec = hog.compute(resized).ravel().astype(np.float32)

        # Morphological edge & adaptive-threshold component geometry (contrast-invariant)
        edges = cv2.Canny(resized, 40, 120)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        n_comp, _labels, stats, _centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
        edge_density = float(edges.mean() / 255.0)
        fg_components = max(0, int(n_comp) - 1)
        max_area_ratio = float(stats[1:, cv2.CC_STAT_AREA].max() / (32.0 * 32.0)) if fg_components > 0 else 0.0
        extra = np.asarray([edge_density, float(fg_components) / 10.0, max_area_ratio], dtype=np.float32)
        feats.append(np.concatenate([hog_vec, extra], axis=0))

    return np.stack(feats, axis=0)


def train_classical_hog_baseline(
    train_split: dict[str, np.ndarray],
    seed: int = 42,
) -> tuple[Pipeline, float, int]:
    """Train classical ``cv2`` HOG+Morphology + ``LogisticRegression`` baseline."""
    t0 = time.perf_counter()
    x_tr = extract_classical_cv2_hog_features(train_split["images"])
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=400, random_state=seed),
    )
    clf.fit(x_tr, train_split["labels"])
    elapsed = round(time.perf_counter() - t0, 3)
    return clf, elapsed, int(x_tr.shape[1])


# ---------------------------------------------------------------------------
# Model 2: Compact PyTorch CNN trained with torchvision.transforms.v2 + SafeTensors
# ---------------------------------------------------------------------------


class CompactVisionQCCNN(nn.Module):
    """Compact 3-stage CNN preserving a 12x12 spatial map for Grad-CAM localization."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 48 -> 24
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(16, 28, kernel_size=3, stride=2, padding=1, bias=False),  # 24 -> 12
            nn.BatchNorm2d(28),
            nn.ReLU(inplace=True),
        )
        self.last_conv = nn.Sequential(
            nn.Conv2d(28, 40, kernel_size=3, stride=1, padding=1, bias=False),  # 12 -> 12
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Linear(40 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.last_conv(x)
        return self.head(self.pool(x).flatten(1))


def build_torchvision_backbone(
    name: str = "mobilenet_v3_small",
    num_classes: int = 4,
) -> nn.Module:
    """Offline-safe ``torchvision.models`` backbone factory (always ``weights=None`` offline)."""
    if name == "mobilenet_v3_small":
        model = tv_models.mobilenet_v3_small(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if name == "resnet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported backbone: {name!r}")


def build_transforms_v2() -> tuple[v2.Compose, v2.Compose]:
    """Return train (augmented) and eval (clean) ``torchvision.transforms.v2`` pipelines."""
    train_tf = v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    eval_tf = v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    return train_tf, eval_tf


def rgb_uint8_to_chw_tensor(images_u8: np.ndarray) -> torch.Tensor:
    """Convert ``(N, H, W, 3) uint8`` array to ``(N, 3, H, W) uint8`` tensor for ``transforms.v2``."""
    return torch.from_numpy(np.transpose(images_u8, (0, 3, 1, 2))).contiguous()


def train_pytorch_cnn_v2(
    train_split: dict[str, np.ndarray],
    val_split: dict[str, np.ndarray],
    config: VisionQCConfig,
) -> tuple[CompactVisionQCCNN, float, int]:
    """Train ``CompactVisionQCCNN`` using ``torchvision.transforms.v2`` + AdamW + cosine schedule."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    t0 = time.perf_counter()

    train_tf, eval_tf = build_transforms_v2()
    x_tr_u8 = rgb_uint8_to_chw_tensor(train_split["images"])
    y_tr = torch.from_numpy(train_split["labels"])
    x_val = eval_tf(rgb_uint8_to_chw_tensor(val_split["images"]))
    y_val = torch.from_numpy(val_split["labels"])

    model = CompactVisionQCCNN(num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    gen = torch.Generator().manual_seed(config.seed)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

    n_samples = x_tr_u8.shape[0]
    for _epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb = train_tf(x_tr_u8[idx])
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_loss = float(F.cross_entropy(model(x_val), y_val).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    elapsed = round(time.perf_counter() - t0, 3)
    params = int(sum(p.numel() for p in model.parameters()))
    return model, elapsed, params


def save_and_verify_safetensors(
    model: CompactVisionQCCNN,
    sample_batch: torch.Tensor,
    artifact_path: Path,
) -> tuple[CompactVisionQCCNN, CheckpointManifest]:
    """Save weights with ``safetensors.torch``, compute SHA-256, reload, and verify < 1e-6 parity."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        orig_logits = model(sample_batch)

    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(artifact_path))
    sha256_hex = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

    reloaded = CompactVisionQCCNN(num_classes=len(CLASS_NAMES))
    reloaded.load_state_dict(load_file(str(artifact_path)))
    reloaded.eval()
    with torch.inference_mode():
        reloaded_logits = reloaded(sample_batch)

    max_diff = float(torch.max(torch.abs(orig_logits - reloaded_logits)).item())
    total_params = int(sum(p.numel() for p in reloaded.parameters()))
    manifest = CheckpointManifest(
        artifact_path=artifact_path.name,
        sha256=sha256_hex,
        num_tensors=len(state_dict),
        total_params=total_params,
        reload_max_abs_diff=max_diff,
        reload_parity_passed=(max_diff < 1e-6),
    )
    return reloaded, manifest


def verify_torchvision_backbone_contract(num_classes: int = 4) -> dict[str, Any]:
    """Instantiate offline ``torchvision.models.mobilenet_v3_small(weights=None)`` and check contract."""
    bb = build_torchvision_backbone("mobilenet_v3_small", num_classes=num_classes)
    bb.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        out = bb(x)
    return {
        "backbone": "mobilenet_v3_small",
        "weights": None,
        "params": int(sum(p.numel() for p in bb.parameters())),
        "output_shape": list(out.shape),
    }
