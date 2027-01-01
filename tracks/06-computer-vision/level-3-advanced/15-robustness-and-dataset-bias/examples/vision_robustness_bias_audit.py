"""Track 06 / Station 15 — Visual Drift Monitoring, Physical Adversarial Patch PGD Audit,
and Subgroup Accuracy/FPR Disparity Gate.

Strictly offline using real PyTorch (GroupNorm CNN + autograd PGD physical patch),
OpenCV (Laplacian blur, median/JPEG squeeze, degradations), SciPy (Wasserstein shift),
scikit-learn (accuracy & confusion-matrix TPR/FPR), NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from sklearn.metrics import accuracy_score, confusion_matrix

cv2.setNumThreads(1)
torch.set_num_threads(1)

CLASS_NAMES = ("horizontal_grating", "vertical_pillars", "concentric_ring", "diagonal_cross")


@dataclass(frozen=True)
class RobustnessBiasConfig:
    """Deterministic configuration for Station 15 Robustness, Adversarial Patch & Bias Audit."""

    seed: int = 42
    image_size: int = 48
    n_train_per_class: int = 6
    n_eval_per_class: int = 7
    patch_size: int = 12
    train_epochs: int = 6
    pgd_steps: int = 16
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Dataset Synthesis & Camera Degradation Streams (48x48 RGB, Zero Color Shortcut)
# ---------------------------------------------------------------------------


def _draw_structural_sample(cls_id: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Render a 48x48 RGB structural inspection image with shared palette (no color shortcut)."""
    # Shared random neutral-warm tint across ALL classes so the CNN must learn geometry
    base_bg = rng.integers(32, 54, size=3, dtype=np.int32)
    fg_col = tuple(int(c) for c in rng.integers(190, 232, size=3))
    img = np.broadcast_to(base_bg.astype(np.uint8), (size, size, 3)).copy()

    cx = int(size // 2 + rng.integers(-3, 4))
    cy = int(size // 2 + rng.integers(-3, 4))

    if cls_id == 0:
        # Horizontal grating bars
        for y in range(6, size - 6, 8):
            cv2.rectangle(img, (6, y), (size - 7, y + 3), fg_col, thickness=-1)
    elif cls_id == 1:
        # Vertical structural pillars
        for x in range(6, size - 6, 8):
            cv2.rectangle(img, (x, 6), (x + 3, size - 7), fg_col, thickness=-1)
    elif cls_id == 2:
        # Concentric inspection rings
        cv2.circle(img, (cx, cy), 17, fg_col, thickness=3)
        cv2.circle(img, (cx, cy), 9, fg_col, thickness=3)
        cv2.circle(img, (cx, cy), 3, fg_col, thickness=-1)
    else:
        # Diagonal X-cross truss
        cv2.line(img, (7, 7), (size - 8, size - 8), fg_col, thickness=4)
        cv2.line(img, (size - 8, 7), (7, size - 8), fg_col, thickness=4)
        cv2.rectangle(img, (cx - 5, cy - 5), (cx + 5, cy + 5), fg_col, thickness=2)

    noise = rng.normal(0.0, 4.0, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_clean_dataset(
    n_per_class: int,
    size: int = 48,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate balanced clean 48x48 RGB uint8 images (N, H, W, 3) and labels (N,)."""
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for cls_id in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            images.append(_draw_structural_sample(cls_id, size, rng))
            labels.append(cls_id)
    order = rng.permutation(len(labels))
    return np.stack(images, axis=0)[order], np.array(labels, dtype=np.int64)[order]


def apply_camera_degradation(
    images: np.ndarray,
    mode: str,
    seed: int = 42,
) -> np.ndarray:
    """Apply realistic camera sensor/environment degradations to uint8 RGB images."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        f_img = img.astype(np.float32)
        if mode in {"clean_ref", "daylight_clean"}:
            deg = f_img
        elif mode == "defocus_blur":
            deg = cv2.GaussianBlur(f_img, (7, 7), sigmaX=2.2)
        elif mode in {"low_light", "low_light_shift"}:
            # Severe underexposure + sensor read noise + dark-current black clipping
            deg = np.clip(f_img * 0.16 - 10.0, 0.0, 255.0) + rng.normal(0.0, 14.0, size=f_img.shape)
        elif mode == "low_contrast":
            # Washed-out misty low-contrast exposure + sensor grain
            deg = 126.0 + (f_img - 126.0) * 0.14 + rng.normal(0.0, 13.0, size=f_img.shape)
        elif mode == "lens_fog_occlusion":
            # Bright milky lens fog + partial dark corner occlusion
            deg = f_img * 0.42 + 128.0
            deg = cv2.GaussianBlur(deg, (5, 5), sigmaX=1.2)
            deg[0:14, 0:16, :] = 35.0
        elif mode == "sensor_noise":
            deg = f_img + rng.normal(0.0, 34.0, size=f_img.shape)
        elif mode == "partial_occlusion":
            deg = f_img.copy()
            h, w, _ = deg.shape
            ox = int(rng.integers(2, w - 16))
            oy = int(rng.integers(2, h - 16))
            deg[oy : oy + 16, ox : ox + 16, :] = 85.0
        else:
            raise ValueError(f"Unknown degradation mode: {mode}")
        out[i] = np.clip(deg, 0.0, 255.0).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# GroupNorm CNN Classifier (Per-Image Normalization Option for Robustness)
# ---------------------------------------------------------------------------


def images_to_tensor(images_u8: np.ndarray, per_image_norm: bool = False) -> torch.Tensor:
    """Convert uint8 (N, H, W, 3) to float32 (N, 3, H, W), optionally with per-image Z-norm."""
    x = images_u8.astype(np.float32) / 255.0
    if per_image_norm:
        mean = x.mean(axis=(1, 2), keepdims=True)
        std = x.std(axis=(1, 2), keepdims=True) + 1e-4
        x = np.clip((x - mean) / std, -3.0, 3.0) * 0.25 + 0.5
    return torch.from_numpy(x.transpose(0, 3, 1, 2)).float()


class RobustnessGroupNormCNN(nn.Module):
    """Fast deterministic GroupNorm CNN with 3x3 spatial pooling & embedding readout."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),  # 24x24
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),  # 12x12
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1),  # 6x6
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Linear(16 * 9, num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_embedding(x))


def train_cnn_classifier(
    x_train_u8: np.ndarray,
    y_train: np.ndarray,
    *,
    hardened: bool,
    epochs: int,
    seed: int,
) -> RobustnessGroupNormCNN:
    """Train either a clean-only standard CNN or an adversarially-hardened GroupNorm CNN."""
    set_deterministic_seed(seed)
    model = RobustnessGroupNormCNN(num_classes=len(CLASS_NAMES))
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_clean_t = images_to_tensor(x_train_u8, per_image_norm=hardened)
    y_t = torch.from_numpy(y_train).long()

    if hardened:
        # Pre-generate multi-cohort augmented training views + random localized patch masks
        aug_views = [
            x_clean_t,
            images_to_tensor(apply_camera_degradation(x_train_u8, "low_light", seed=seed + 1), per_image_norm=True),
            images_to_tensor(apply_camera_degradation(x_train_u8, "low_contrast", seed=seed + 2), per_image_norm=True),
            images_to_tensor(apply_camera_degradation(x_train_u8, "sensor_noise", seed=seed + 3), per_image_norm=True),
            images_to_tensor(apply_camera_degradation(x_train_u8, "partial_occlusion", seed=seed + 4), per_image_norm=True),
        ]
        x_all = torch.cat(aug_views, dim=0)
        y_all = y_t.repeat(len(aug_views))
    else:
        x_all = x_clean_t
        y_all = y_t

    rng = np.random.default_rng(seed + 33)
    batch_size = 48
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(y_all)))
        for start in range(0, len(y_all), batch_size):
            idx = perm[start : start + batch_size]
            xb = x_all[idx].clone()
            yb = y_all[idx]
            if hardened and ep >= 2:
                # Adversarial patch inoculation: inject high-contrast random 12x12 patches
                # into half of each batch so the CNN ignores localized high-frequency patches
                half = len(xb) // 2
                py = int(rng.integers(0, xb.shape[2] - 12))
                px = int(rng.integers(0, xb.shape[3] - 12))
                noise_patch = torch.from_numpy(
                    rng.uniform(0.0, 1.0, size=(half, 3, 12, 12)).astype(np.float32)
                )
                xb[:half, :, py : py + 12, px : px + 12] = noise_patch
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Part A: Real Visual Drift & Camera Sensor Degradation Monitor
# ---------------------------------------------------------------------------


def compute_histogram_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 8) -> float:
    """Compute smoothed Population Stability Index (PSI) between two [0, 255] luminance arrays."""
    edges = np.linspace(0.0, 255.0, bins + 1)
    p, _ = np.histogram(ref_vals, bins=edges)
    q, _ = np.histogram(cur_vals, bins=edges)
    p_prob = (p + 1.0) / float(p.sum() + bins)
    q_prob = (q + 1.0) / float(q.sum() + bins)
    return float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))


def run_visual_drift_monitor(
    ref_images: np.ndarray,
    val_clean_images: np.ndarray,
    embed_model: RobustnessGroupNormCNN,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Laplacian-blur variance, illumination PSI, HSV Wasserstein, and CNN embedding drift."""
    streams = {
        "clean_val": val_clean_images,
        "defocus_blur": apply_camera_degradation(val_clean_images, "defocus_blur", seed=seed + 10),
        "low_light_shift": apply_camera_degradation(val_clean_images, "low_light_shift", seed=seed + 11),
        "lens_fog_occlusion": apply_camera_degradation(val_clean_images, "lens_fog_occlusion", seed=seed + 12),
    }

    def _extract_stats(imgs: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        lap_vars = [float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for im in imgs]
        luma = np.concatenate([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).ravel() for im in imgs]).astype(np.float32)
        hsv_v = np.concatenate([cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[:, :, 2].ravel() for im in imgs]).astype(
            np.float32
        )
        with torch.no_grad():
            emb = embed_model.extract_embedding(images_to_tensor(imgs, per_image_norm=False)).numpy()
        return float(np.mean(lap_vars)), luma, hsv_v, emb

    ref_lap, ref_luma, ref_hsv_v, ref_emb = _extract_stats(ref_images)
    ref_emb_mean = ref_emb.mean(axis=0)

    report_streams: dict[str, dict[str, Any]] = {}
    for name, imgs in streams.items():
        lap_var, luma, hsv_v, emb = _extract_stats(imgs)
        blur_ratio = lap_var / max(ref_lap, 1e-6)
        psi = compute_histogram_psi(ref_luma, luma, bins=16)
        w_dist = float(wasserstein_distance(ref_hsv_v / 255.0, hsv_v / 255.0))
        emb_shift = float(np.linalg.norm(emb.mean(axis=0) - ref_emb_mean))

        blur_alert = blur_ratio < 0.45
        illumination_alert = psi > 0.20 or w_dist > 0.08
        drift_alert = bool(blur_alert or illumination_alert or emb_shift > 1.2)
        report_streams[name] = {
            "laplacian_variance": round(lap_var, 2),
            "focus_ratio_vs_ref": round(blur_ratio, 4),
            "illumination_psi": round(psi, 4),
            "hsv_wasserstein": round(w_dist, 4),
            "cnn_embedding_shift": round(emb_shift, 4),
            "blur_alert": blur_alert,
            "illumination_alert": illumination_alert,
            "drift_alert": drift_alert,
        }

    return {
        "ref_laplacian_variance": round(ref_lap, 2),
        "streams": report_streams,
    }


# ---------------------------------------------------------------------------
# Part B: Physical Adversarial Patch (12x12 PyTorch Autograd PGD) & Defense
# ---------------------------------------------------------------------------


def apply_median_jpeg_squeeze(images_u8: np.ndarray, jpeg_quality: int = 45) -> np.ndarray:
    """Apply spatial median filtering + JPEG compression squeeze defense via OpenCV."""
    out = np.empty_like(images_u8)
    for i, img in enumerate(images_u8):
        med = cv2.medianBlur(img, ksize=3)
        bgr = cv2.cvtColor(med, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out[i] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        else:
            out[i] = med
    return out


def optimize_physical_adversarial_patch(
    model: RobustnessGroupNormCNN,
    x_eval_u8: np.ndarray,
    y_eval: np.ndarray,
    *,
    patch_size: int = 12,
    steps: int = 16,
    step_size: float = 0.14,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize a localized 12x12 RGB physical adversarial patch via PyTorch autograd PGD."""
    set_deterministic_seed(seed)
    x_clean = images_to_tensor(x_eval_u8, per_image_norm=False)
    y_t = torch.from_numpy(y_eval).long()

    # Place localized 12x12 patch in center inspection zone (6.25% of 48x48 pixels)
    py, px = 18, 18
    patch = torch.full((x_clean.shape[0], 3, patch_size, patch_size), 0.5, dtype=torch.float32, requires_grad=True)

    for _ in range(steps):
        patched = x_clean.clone()
        patched[:, :, py : py + patch_size, px : px + patch_size] = patch
        logits = model(patched)
        loss = F.cross_entropy(logits, y_t)
        grad = torch.autograd.grad(loss, patch)[0]
        with torch.no_grad():
            patch.add_(step_size * grad.sign())
            patch.clamp_(0.0, 1.0)
        patch.requires_grad_(True)

    with torch.no_grad():
        patched_final = x_clean.clone()
        patched_final[:, :, py : py + patch_size, px : px + patch_size] = patch.detach()
        patched_u8 = np.clip(patched_final.numpy().transpose(0, 2, 3, 1) * 255.0, 0, 255).astype(np.uint8)
        patch_u8 = np.clip(patch.detach()[0].numpy().transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

    return patched_u8, patch_u8


def run_adversarial_patch_audit(
    std_model: RobustnessGroupNormCNN,
    hardened_model: RobustnessGroupNormCNN,
    x_eval_u8: np.ndarray,
    y_eval: np.ndarray,
    cfg: RobustnessBiasConfig,
) -> dict[str, Any]:
    """Run PGD physical patch attack against Standard CNN and measure defended recovery."""
    with torch.no_grad():
        std_clean_preds = std_model(images_to_tensor(x_eval_u8, per_image_norm=False)).argmax(dim=1).numpy()
        hard_clean_preds = hardened_model(images_to_tensor(x_eval_u8, per_image_norm=True)).argmax(dim=1).numpy()

    std_clean_acc = float(accuracy_score(y_eval, std_clean_preds))
    hard_clean_acc = float(accuracy_score(y_eval, hard_clean_preds))

    pgd_steps = 2 if cfg.fast else cfg.pgd_steps
    patched_u8, patch_u8 = optimize_physical_adversarial_patch(
        std_model,
        x_eval_u8,
        y_eval,
        patch_size=cfg.patch_size,
        steps=pgd_steps,
        step_size=0.22,
        seed=cfg.seed + 77,
    )

    with torch.no_grad():
        std_patched_preds = std_model(images_to_tensor(patched_u8, per_image_norm=False)).argmax(dim=1).numpy()
        squeezed_u8 = apply_median_jpeg_squeeze(patched_u8, jpeg_quality=45)
        defended_preds = hardened_model(images_to_tensor(squeezed_u8, per_image_norm=True)).argmax(dim=1).numpy()

    std_patched_acc = float(accuracy_score(y_eval, std_patched_preds))
    defended_patched_acc = float(accuracy_score(y_eval, defended_preds))

    return {
        "patch_size": cfg.patch_size,
        "patch_area_fraction": round((cfg.patch_size ** 2) / float(cfg.image_size ** 2), 4),
        "std_clean_acc": round(std_clean_acc, 4),
        "std_patched_acc": round(std_patched_acc, 4),
        "std_attack_drop": round(std_clean_acc - std_patched_acc, 4),
        "hardened_clean_acc": round(hard_clean_acc, 4),
        "defended_patched_acc": round(defended_patched_acc, 4),
        "defense_recovery_gain": round(defended_patched_acc - std_patched_acc, 4),
        "sample_clean_rgb": x_eval_u8[0],
        "sample_patched_rgb": patched_u8[0],
        "sample_squeezed_rgb": squeezed_u8[0],
        "patch_rgb": patch_u8,
    }


# ---------------------------------------------------------------------------
# Part C: Subgroup Accuracy, Macro TPR & Macro FPR Disparity Audit
# ---------------------------------------------------------------------------


def _cohort_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    """Compute Accuracy, Macro TPR, and Macro FPR from confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    tprs: list[float] = []
    fprs: list[float] = []
    total = int(cm.sum())
    for c in range(num_classes):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = total - tp - fn - fp
        tprs.append(tp / max(tp + fn, 1))
        fprs.append(fp / max(fp + tn, 1))
    return {
        "accuracy": round(acc, 4),
        "macro_tpr": round(float(np.mean(tprs)), 4),
        "macro_fpr": round(float(np.mean(fprs)), 4),
    }


def evaluate_subgroup_disparity(
    model: RobustnessGroupNormCNN,
    x_eval_u8: np.ndarray,
    y_eval: np.ndarray,
    *,
    per_image_norm: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit accuracy, TPR, and FPR disparities across illumination/contrast/noise/occlusion cohorts."""
    cohorts = ("daylight_clean", "low_light", "low_contrast", "sensor_noise", "partial_occlusion")
    per_cohort: dict[str, dict[str, float]] = {}
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for idx, cohort in enumerate(cohorts):
        imgs = apply_camera_degradation(x_eval_u8, cohort, seed=seed + 200 + idx)
        with torch.no_grad():
            preds = model(images_to_tensor(imgs, per_image_norm=per_image_norm)).argmax(dim=1).numpy()
        per_cohort[cohort] = _cohort_metrics(y_eval, preds, num_classes=len(CLASS_NAMES))
        all_true.append(y_eval)
        all_pred.append(preds)

    overall_acc = float(accuracy_score(np.concatenate(all_true), np.concatenate(all_pred)))
    accs = [m["accuracy"] for m in per_cohort.values()]
    fprs = [m["macro_fpr"] for m in per_cohort.values()]
    worst_group_acc = float(min(accs))
    best_group_acc = float(max(accs))
    acc_disparity_gap = best_group_acc - worst_group_acc
    fpr_disparity_gap = float(max(fprs) - min(fprs))

    gate_passed = bool(worst_group_acc >= 0.82 and acc_disparity_gap <= 0.14 and fpr_disparity_gap <= 0.08)
    return {
        "cohorts": per_cohort,
        "overall_acc": round(overall_acc, 4),
        "worst_group_acc": round(worst_group_acc, 4),
        "acc_disparity_gap": round(acc_disparity_gap, 4),
        "fpr_disparity_gap": round(fpr_disparity_gap, 4),
        "gate_status": "PASS" if gate_passed else "DISPARITY_ALERT",
    }


def run_robustness_bias_lab(config: RobustnessBiasConfig | None = None) -> dict[str, Any]:
    """Run complete Station 15 visual drift, physical adversarial patch PGD, and subgroup bias audit."""
    cfg = config or RobustnessBiasConfig()
    set_deterministic_seed(cfg.seed)

    n_tr = 3 if cfg.fast else cfg.n_train_per_class
    n_ev = 3 if cfg.fast else cfg.n_eval_per_class
    x_train, y_train = generate_clean_dataset(n_tr, size=cfg.image_size, seed=cfg.seed)
    x_eval, y_eval = generate_clean_dataset(n_ev, size=cfg.image_size, seed=cfg.seed + 500)

    epochs = 2 if cfg.fast else cfg.train_epochs
    std_model = train_cnn_classifier(x_train, y_train, hardened=False, epochs=epochs, seed=cfg.seed + 1)
    hardened_model = train_cnn_classifier(x_train, y_train, hardened=True, epochs=epochs, seed=cfg.seed + 2)

    drift = run_visual_drift_monitor(x_train[:32], x_eval, std_model, seed=cfg.seed)
    adv_patch = run_adversarial_patch_audit(std_model, hardened_model, x_eval, y_eval, cfg)
    std_bias = evaluate_subgroup_disparity(std_model, x_eval, y_eval, per_image_norm=False, seed=cfg.seed)
    hard_bias = evaluate_subgroup_disparity(hardened_model, x_eval, y_eval, per_image_norm=True, seed=cfg.seed)

    return {
        "seed": cfg.seed,
        "drift": drift,
        "adversarial_patch": adv_patch,
        "subgroup_std": std_bias,
        "subgroup_hardened": hard_bias,
    }


def plot_robustness_bias_diagnostics(report: dict[str, Any], out_path: Path | str | None = None) -> plt.Figure:
    """Create 3-panel diagnostic figure: (1) Visual Drift, (2) Adversarial Patch & Defense, (3) Subgroup Disparity."""
    fig = plt.figure(figsize=(12.8, 4.0), dpi=72)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.2], wspace=0.30)

    # Panel 1: Laplacian Focus Ratio & Illumination PSI across Camera Streams
    ax1 = fig.add_subplot(gs[0])
    streams = report["drift"]["streams"]
    s_names = list(streams.keys())
    short_s = ["Clean", "Defocus", "LowLight", "LensFog"]
    focus_ratios = [streams[k]["focus_ratio_vs_ref"] for k in s_names]
    psis = [min(streams[k]["illumination_psi"], 2.5) for k in s_names]

    x_s = np.arange(len(s_names))
    w_bar = 0.36
    ax1.bar(x_s - w_bar / 2, focus_ratios, w_bar, label="Laplacian Focus Ratio", color="#42A5F5")
    ax1.bar(x_s + w_bar / 2, psis, w_bar, label="Illumination PSI (cap 2.5)", color="#FFA726")
    ax1.axhline(0.45, color="#1565C0", linestyle=":", linewidth=1.0, label="Blur Alert (<0.45)")
    ax1.axhline(0.20, color="#E65100", linestyle="--", linewidth=1.0, label="PSI Alert (>0.20)")
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(short_s, fontsize=8.5)
    ax1.set_ylabel("Drift Metric", fontsize=9)
    ax1.set_title("Visual Drift & Sensor Degradation", fontsize=9.5)
    ax1.legend(fontsize=7.0, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Clean vs Physical 12x12 Adversarial Patch + Defense Recovery Bars
    adv = report["adversarial_patch"]
    sub2 = gs[1].subgridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.38)
    sub2_img = sub2[0].subgridspec(1, 3, wspace=0.10)
    for idx, (im, ttl) in enumerate(
        [
            (adv["sample_clean_rgb"], "Clean 48x48"),
            (adv["sample_patched_rgb"], "PGD 12x12 Patch"),
            (adv["sample_squeezed_rgb"], "Median+JPEG Def"),
        ]
    ):
        ax_i = fig.add_subplot(sub2_img[idx])
        ax_i.imshow(im)
        ax_i.set_title(ttl, fontsize=8)
        ax_i.axis("off")

    ax2b = fig.add_subplot(sub2[1])
    bar_labels = ["Std Clean", "Std + Patch", "Def + Patch"]
    bar_vals = [adv["std_clean_acc"], adv["std_patched_acc"], adv["defended_patched_acc"]]
    bar_cols = ["#66BB6A", "#EF5350", "#26A69A"]
    ax2b.bar(bar_labels, bar_vals, color=bar_cols, width=0.55)
    ax2b.set_ylim(0.0, 1.12)
    ax2b.set_ylabel("Accuracy", fontsize=8.5)
    ax2b.set_title(f"Physical Patch Attack & Defense (+{adv['defense_recovery_gain']:.0%})", fontsize=9)
    ax2b.grid(axis="y", alpha=0.25)

    # Panel 3: Subgroup Accuracy & FPR Disparity Audit
    ax3 = fig.add_subplot(gs[2])
    std_b = report["subgroup_std"]
    hard_b = report["subgroup_hardened"]
    c_names = list(std_b["cohorts"].keys())
    c_short = ["Clean", "LowLt", "LowCon", "Noise", "Occl"]
    std_accs = [std_b["cohorts"][k]["accuracy"] for k in c_names]
    hard_accs = [hard_b["cohorts"][k]["accuracy"] for k in c_names]

    x_c = np.arange(len(c_names))
    ax3.bar(x_c - 0.19, std_accs, 0.36, label=f"Std ({std_b['gate_status']})", color="#EF5350")
    ax3.bar(x_c + 0.19, hard_accs, 0.36, label=f"Hardened ({hard_b['gate_status']})", color="#26A69A")
    ax3.axhline(0.82, color="#37474F", linestyle="--", linewidth=1.1, label="Worst-Group Gate (0.82)")
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(c_short, fontsize=8.5)
    ax3.set_ylim(0.0, 1.14)
    ax3.set_ylabel("Cohort Accuracy", fontsize=9)
    ax3.set_title(
        f"Subgroup Disparity: Gap {std_b['acc_disparity_gap']:.0%} -> {hard_b['acc_disparity_gap']:.0%}",
        fontsize=9.5,
    )
    ax3.legend(fontsize=7.2, loc="lower left")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Track 06 / Station 15 — Visual Drift Monitor, Physical PGD Adversarial Patch & Subgroup Bias Gate",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=72, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Station 15 Visual Drift, Adversarial Patch & Subgroup Bias Audit."""
    parser = argparse.ArgumentParser(description="Track 06 Station 15 Robustness & Bias Audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save 3-panel PNG")
    args = parser.parse_args(argv)

    cfg = RobustnessBiasConfig(seed=args.seed, fast=args.fast)
    report = run_robustness_bias_lab(cfg)

    st = report["drift"]["streams"]
    adv = report["adversarial_patch"]
    sb = report["subgroup_std"]
    hb = report["subgroup_hardened"]
    print(
        f"[Drift] clean_alert={st['clean_val']['drift_alert']} | "
        f"defocus_ratio={st['defocus_blur']['focus_ratio_vs_ref']:.2f} (alert={st['defocus_blur']['blur_alert']}) | "
        f"lowlight_psi={st['low_light_shift']['illumination_psi']:.2f} (w={st['low_light_shift']['hsv_wasserstein']:.2f})"
    )
    print(
        f"[AdversarialPatch] std_clean={adv['std_clean_acc']:.3f} -> std_patched={adv['std_patched_acc']:.3f} "
        f"(drop={adv['std_attack_drop']:.3f}) -> defended={adv['defended_patched_acc']:.3f}"
    )
    print(
        f"[SubgroupGate] std(worst={sb['worst_group_acc']:.3f}, gap={sb['acc_disparity_gap']:.3f}, {sb['gate_status']}) "
        f"-> hardened(worst={hb['worst_group_acc']:.3f}, gap={hb['acc_disparity_gap']:.3f}, {hb['gate_status']})"
    )

    if args.out:
        fig = plot_robustness_bias_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"[Saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
