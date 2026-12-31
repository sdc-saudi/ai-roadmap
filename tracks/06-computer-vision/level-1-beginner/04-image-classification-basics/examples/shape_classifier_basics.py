"""Track 06 / Station 04: Image Classification Backbones, Clever Hans Shortcuts & Grad-CAM.

Production-grade computer vision classification lab using real ``torchvision.models``
(``resnet18``, ``mobilenet_v3_small``, ``convnext_tiny`` — strictly ``weights=None``
offline), ``torch``, ``cv2``, ``numpy``, and ``matplotlib``:
  1. Multi-scale spatial feature pyramid inspection (strides 4, 8, 16, 32) via PyTorch
     forward hooks, exact parameter counts, analytical MACs/FLOPs (with group-aware
     depthwise separable accounting), and single-thread CPU latency benchmarking.
  2. Controlled Background-Shortcut ("Clever Hans") experiment: train two compact real
     PyTorch CNNs on 48x48 RGB industrial inspection parts — one where class correlates
     with a top-left corner color watermark (collapsing on shifted test sets), and one
     with randomized watermarks/backgrounds (generalizing cleanly across domain shift).
  3. Genuine Grad-CAM (Selvaraju et al., 2017) via PyTorch forward & backward hooks,
     quantifying foreground-vs-corner attribution mass ratio to expose the shortcut
     model mathematically.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

cv2.setNumThreads(1)
torch.set_num_threads(1)

CLASS_NAMES: tuple[str, ...] = ("gear_ring", "bracket_cross", "bolt_diamond")

# Distinct corner watermark RGB colors used in the controlled Clever Hans experiment
WATERMARK_COLORS: tuple[tuple[int, int, int], ...] = (
    (225, 42, 42),   # Vivid red
    (38, 205, 68),   # Vivid green
    (42, 108, 232),  # Vivid blue
)

BACKBONE_PYRAMID_SPECS: dict[str, tuple[str, ...]] = {
    "resnet18": ("layer1", "layer2", "layer3", "layer4"),
    "mobilenet_v3_small": ("features.1", "features.2", "features.4", "features.9"),
    "convnext_tiny": ("features.1", "features.3", "features.5", "features.7"),
}


@dataclass(frozen=True)
class ClassificationLabConfig:
    """Configuration for deterministic Track 06 / Station 04 lab execution."""

    seed: int = 42
    image_size: int = 48
    backbone_input_size: int = 128
    n_train_per_class: int = 44
    n_val_per_class: int = 20
    n_shift_per_class: int = 27
    epochs: int = 14
    batch_size: int = 32
    lr: float = 4.5e-3
    watermark_size: int = 11


def _set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_conv_and_linear_macs(model: nn.Module, x: torch.Tensor) -> tuple[int, dict[str, tuple[int, ...]]]:
    """Compute exact analytical MACs for Conv2d/Linear layers and record pyramid shapes."""
    total_macs = 0
    layer_shapes: dict[str, tuple[int, ...]] = {}
    hooks: list[Any] = []

    def _conv_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        # out: (N, C_out, H_out, W_out)
        n, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += int(n * c_out * h_out * w_out * c_in_per_group * k_h * k_w)

    def _linear_hook(mod: nn.Linear, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        batch = int(out.numel() // mod.out_features)
        total_macs += int(batch * mod.in_features * mod.out_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(_conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(_linear_hook))

    try:
        with torch.inference_mode():
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()
    return total_macs, layer_shapes


def benchmark_torchvision_backbones(
    input_size: int = 128,
    seed: int = 42,
    latency_runs: int = 2,
) -> dict[str, dict[str, Any]]:
    """Inspect strides (4, 8, 16, 32), params, analytical MACs/FLOPs, and CPU latency.

    Always instantiates ``weights=None`` so offline CI never performs network downloads.
    """
    _set_deterministic_seed(seed)
    x = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    builders = {
        "resnet18": lambda: tv_models.resnet18(weights=None),
        "mobilenet_v3_small": lambda: tv_models.mobilenet_v3_small(weights=None),
        "convnext_tiny": lambda: tv_models.convnext_tiny(weights=None),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, builder in builders.items():
        model = builder()
        model.eval()
        stage_names = BACKBONE_PYRAMID_SPECS[name]
        mod_map = dict(model.named_modules())
        pyramid_shapes: dict[str, tuple[int, ...]] = {}
        stage_hooks: list[Any] = []

        for stage in stage_names:
            def _make_hook(stage_key: str, store: dict[str, tuple[int, ...]] = pyramid_shapes) -> Any:
                def _hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    store[stage_key] = tuple(int(d) for d in out.shape)
                return _hook

            stage_hooks.append(mod_map[stage].register_forward_hook(_make_hook(stage)))

        try:
            macs, _ = _count_conv_and_linear_macs(model, x)
        finally:
            for h in stage_hooks:
                h.remove()

        # Single warm-up + timed CPU inference runs
        with torch.inference_mode():
            out_logits = model(x)
            latencies_ms: list[float] = []
            for _ in range(max(1, latency_runs)):
                t0 = time.perf_counter()
                _ = model(x)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        strides = [input_size // pyramid_shapes[s][-1] for s in stage_names]
        channels = [pyramid_shapes[s][1] for s in stage_names]
        params = int(sum(p.numel() for p in model.parameters()))

        results[name] = {
            "params": params,
            "params_m": round(params / 1e6, 3),
            "macs": macs,
            "gmacs": round(macs / 1e9, 4),
            "gflops": round((2 * macs) / 1e9, 4),
            "cpu_latency_ms": round(float(np.median(latencies_ms)), 2),
            "output_shape": tuple(int(d) for d in out_logits.shape),
            "pyramid_stages": list(stage_names),
            "pyramid_shapes": {k: list(v) for k, v in pyramid_shapes.items()},
            "pyramid_strides": strides,
            "pyramid_channels": channels,
        }
    return results


def _render_inspection_part(
    class_idx: int,
    rng: np.random.Generator,
    *,
    image_size: int = 48,
    watermark_color: tuple[int, int, int] | None = None,
    watermark_size: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a realistic 48x48 RGB industrial inspection image with foreground/corner masks.

    Returns ``(rgb_uint8, fg_mask_uint8, corner_mask_uint8)``.
    Foreground geometry is distinct per class while background tint and illumination
    vary smoothly across samples.
    """
    h = w = image_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth randomized industrial conveyor / matte-metal background (no class tint!)
    base_rgb = rng.uniform(55.0, 125.0, size=(1, 1, 3)).astype(np.float32)
    grad_x = rng.uniform(-18.0, 18.0) * (xx / w - 0.5)
    grad_y = rng.uniform(-18.0, 18.0) * (yy / h - 0.5)
    bg = np.clip(base_rgb + (grad_x + grad_y)[..., None], 25.0, 175.0)
    img = bg.astype(np.uint8)

    fg_mask = np.zeros((h, w), dtype=np.uint8)
    # Keep object centered away from the top-left watermark patch so attribution separation is clean
    cx = int(round(w * 0.56 + rng.integers(-3, 4)))
    cy = int(round(h * 0.56 + rng.integers(-3, 4)))
    scale = float(rng.uniform(0.88, 1.08))

    # Bright metallic foreground color (independent of class!)
    fg_val = int(rng.integers(195, 240))
    fg_tint = (
        int(np.clip(fg_val + rng.integers(-15, 16), 175, 250)),
        int(np.clip(fg_val + rng.integers(-15, 16), 175, 250)),
        int(np.clip(fg_val + rng.integers(-15, 16), 175, 250)),
    )
    hole_color = tuple(int(np.clip(c * 0.45, 15, 95)) for c in bg[cy, cx])

    if class_idx == 0:
        # gear_ring: thick circular ring with hollow center + radial notches
        outer_r = int(round(12 * scale))
        inner_r = int(round(6 * scale))
        cv2.circle(img, (cx, cy), outer_r, fg_tint, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), inner_r, hole_color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(fg_mask, (cx, cy), outer_r, 1, thickness=-1)
    elif class_idx == 1:
        # bracket_cross: orthogonal metallic cross / plus bracket
        arm = int(round(12 * scale))
        thick = max(3, int(round(3.5 * scale)))
        cv2.rectangle(img, (cx - arm, cy - thick), (cx + arm, cy + thick), fg_tint, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (cx - thick, cy - arm), (cx + thick, cy + arm), fg_tint, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(fg_mask, (cx - arm, cy - thick), (cx + arm, cy + thick), 1, -1)
        cv2.rectangle(fg_mask, (cx - thick, cy - arm), (cx + thick, cy + arm), 1, -1)
    else:
        # bolt_diamond: sharp rotated diamond plate with internal diagonal slit
        rad = int(round(13 * scale))
        pts = np.array(
            [[cx, cy - rad], [cx + rad, cy], [cx, cy + rad], [cx - rad, cy]],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(img, pts, fg_tint, lineType=cv2.LINE_AA)
        cv2.line(img, (cx - rad // 2, cy), (cx + rad // 2, cy), hole_color, thickness=2, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(fg_mask, pts, 1)

    corner_mask = np.zeros((h, w), dtype=np.uint8)
    corner_mask[1 : 1 + watermark_size, 1 : 1 + watermark_size] = 1
    if watermark_color is not None:
        cv2.rectangle(
            img,
            (1, 1),
            (watermark_size, watermark_size),
            watermark_color,
            thickness=-1,
        )

    # Mild Gaussian sensor noise
    noise = rng.normal(0.0, 5.5, size=img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return img, fg_mask, corner_mask


def generate_shortcut_dataset(
    n_per_class: int,
    *,
    mode: str,
    seed: int,
    image_size: int = 48,
    watermark_size: int = 11,
) -> dict[str, np.ndarray]:
    """Generate controlled RGB inspection splits for Clever Hans shortcut analysis.

    Modes:
      - ``"correlated"``: class ``c`` always gets ``WATERMARK_COLORS[c]`` (shortcut).
      - ``"swapped"``: class ``c`` gets ``WATERMARK_COLORS[(c + 1) % 3]`` or ``None`` (domain shift).
      - ``"randomized"``: watermark color is chosen uniformly at random or omitted (debiased).
    """
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    fg_masks: list[np.ndarray] = []
    corner_masks: list[np.ndarray] = []

    for cls_idx in range(len(CLASS_NAMES)):
        for sample_i in range(n_per_class):
            if mode == "correlated":
                wm_color: tuple[int, int, int] | None = WATERMARK_COLORS[cls_idx]
            elif mode == "swapped":
                # 2/3 swapped to wrong-class watermark, 1/3 removed completely
                if sample_i % 3 == 2:
                    wm_color = None
                else:
                    wrong_cls = (cls_idx + 1 + (sample_i % 2)) % len(CLASS_NAMES)
                    wm_color = WATERMARK_COLORS[wrong_cls]
            elif mode == "randomized":
                pick = int(rng.integers(0, len(WATERMARK_COLORS) + 1))
                wm_color = None if pick == len(WATERMARK_COLORS) else WATERMARK_COLORS[pick]
            else:
                raise ValueError(f"Unknown dataset mode: {mode!r}")

            rgb, fg, corner = _render_inspection_part(
                cls_idx,
                rng,
                image_size=image_size,
                watermark_color=wm_color,
                watermark_size=watermark_size,
            )
            images.append(rgb)
            labels.append(cls_idx)
            fg_masks.append(fg)
            corner_masks.append(corner)

    perm = rng.permutation(len(labels))
    return {
        "images": np.stack(images, axis=0)[perm],
        "labels": np.asarray(labels, dtype=np.int64)[perm],
        "fg_masks": np.stack(fg_masks, axis=0)[perm],
        "corner_masks": np.stack(corner_masks, axis=0)[perm],
    }


def images_to_tensor(images_uint8: np.ndarray) -> torch.Tensor:
    """Convert ``(N, H, W, 3) uint8`` RGB array to normalized ``(N, 3, H, W) float32``."""
    arr = images_uint8.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).contiguous()


class CompactInspectionCNN(nn.Module):
    """Compact 3-stage PyTorch CNN preserving a 12x12 spatial map for crisp Grad-CAM."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 48 -> 24
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 24 -> 12
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.last_conv = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1, bias=False),  # 12 -> 12
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.last_conv(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def train_inspection_cnn(
    train_split: dict[str, np.ndarray],
    val_id_split: dict[str, np.ndarray],
    test_shift_split: dict[str, np.ndarray],
    *,
    config: ClassificationLabConfig,
    seed: int,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train ``CompactInspectionCNN`` and record per-epoch ID vs shifted-test trajectories."""
    _set_deterministic_seed(seed)
    dev = device or torch.device("cpu")
    model = CompactInspectionCNN(num_classes=len(CLASS_NAMES)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)

    x_train = images_to_tensor(train_split["images"]).to(dev)
    y_train = torch.from_numpy(train_split["labels"]).to(dev)
    x_val = images_to_tensor(val_id_split["images"]).to(dev)
    y_val = torch.from_numpy(val_id_split["labels"]).to(dev)
    x_shift = images_to_tensor(test_shift_split["images"]).to(dev)
    y_shift = torch.from_numpy(test_shift_split["labels"]).to(dev)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_id_acc": [],
        "test_shift_acc": [],
    }
    n_samples = x_train.shape[0]
    gen = torch.Generator().manual_seed(seed)

    for _epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n_samples, generator=gen)
        epoch_loss = 0.0
        for start in range(0, n_samples, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * xb.shape[0]

        model.eval()
        with torch.inference_mode():
            val_acc = float((model(x_val).argmax(dim=1) == y_val).float().mean().item())
            shift_acc = float((model(x_shift).argmax(dim=1) == y_shift).float().mean().item())

        history["train_loss"].append(round(epoch_loss / n_samples, 4))
        history["val_id_acc"].append(round(val_acc, 4))
        history["test_shift_acc"].append(round(shift_acc, 4))

    return {
        "model": model.cpu(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "final_train_loss": history["train_loss"][-1],
        "final_val_id_acc": history["val_id_acc"][-1],
        "final_test_shift_acc": history["test_shift_acc"][-1],
        "shift_drop": round(history["val_id_acc"][-1] - history["test_shift_acc"][-1], 4),
    }


def compute_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute exact Grad-CAM heatmap via PyTorch forward & backward hooks.

    Implements Selvaraju et al. (2017):
      alpha_k^c = (1 / Z) * sum_{i,j} (d y^c / d A^k_{i,j})
      L^c_Grad-CAM = ReLU(sum_k alpha_k^c * A^k)
    """
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def _bwd_hook(_m: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        x = image_tensor.detach().clone()
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        pred_cls = int(logits.argmax(dim=1).item())
        cls_id = pred_cls if target_class is None else int(target_class)
        score = logits[0, cls_id]
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    act = activations[0][0]   # (K, H', W')
    grad = gradients[0][0]    # (K, H', W')
    weights = grad.mean(dim=(1, 2))  # alpha_k^c: (K,)
    cam = torch.relu(torch.sum(weights[:, None, None] * act, dim=0))  # (H', W')
    cam_np = cam.cpu().numpy().astype(np.float32)

    h, w = int(image_tensor.shape[-2]), int(image_tensor.shape[-1])
    cam_up = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_max = float(cam_up.max())
    if cam_max > 1e-8:
        cam_up = cam_up / cam_max
    return cam_up, pred_cls


def evaluate_gradcam_attribution(
    model: CompactInspectionCNN,
    eval_split: dict[str, np.ndarray],
    max_samples: int = 24,
) -> dict[str, Any]:
    """Quantify Grad-CAM foreground-vs-corner attribution mass ratio across eval images."""
    n = min(max_samples, len(eval_split["labels"]))
    x_all = images_to_tensor(eval_split["images"][:n])
    fg_ratios: list[float] = []
    corner_ratios: list[float] = []
    sample_cams: list[np.ndarray] = []

    for i in range(n):
        true_cls = int(eval_split["labels"][i])
        cam, _ = compute_gradcam(model, model.last_conv, x_all[i], target_class=true_cls)
        total_mass = float(cam.sum()) + 1e-8
        fg_mass = float((cam * eval_split["fg_masks"][i]).sum()) / total_mass
        corner_mass = float((cam * eval_split["corner_masks"][i]).sum()) / total_mass
        fg_ratios.append(fg_mass)
        corner_ratios.append(corner_mass)
        if i < 4:
            sample_cams.append(cam)

    return {
        "mean_fg_mass_ratio": round(float(np.mean(fg_ratios)), 4),
        "mean_corner_mass_ratio": round(float(np.mean(corner_ratios)), 4),
        "fg_to_corner_ratio": round(float(np.mean(fg_ratios) / (np.mean(corner_ratios) + 1e-4)), 3),
        "sample_cams": sample_cams,
    }


def _overlay_cam_rgb(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over an RGB image using OpenCV JET colormap."""
    heat_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 0.55, heat_rgb, 0.45, 0.0)
    return blended


def plot_classification_diagnostics(
    report: dict[str, Any],
    out_path: Path | None = None,
) -> plt.Figure:
    """Render a 3-panel diagnostic figure (backbones, Grad-CAM comparison, shift curves)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)

    # Panel 1: Torchvision Backbone Parameters vs Analytical GFLOPs & Latency
    bb = report["backbones"]
    names = list(bb.keys())
    params_m = [bb[n]["params_m"] for n in names]
    lat_ms = [bb[n]["cpu_latency_ms"] for n in names]
    x_pos = np.arange(len(names))
    bars = axes[0].bar(x_pos - 0.18, params_m, width=0.35, color="#1f77b4", label="Params (M)")
    ax0_r = axes[0].twinx()
    bars2 = ax0_r.bar(x_pos + 0.18, lat_ms, width=0.35, color="#ff7f0e", label="CPU Latency (ms)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["ResNet-18", "MobileNetV3-S", "ConvNeXt-Tiny"], fontsize=9)
    axes[0].set_ylabel("Parameters (Millions)", color="#1f77b4")
    ax0_r.set_ylabel("CPU Latency 128x128 (ms)", color="#ff7f0e")
    axes[0].set_title("1. Torchvision Backbones (weights=None)")
    for b, n in zip(bars, names, strict=True):
        axes[0].text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.6,
            f"{bb[n]['gflops']:.2f} GF",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    lines_l, labels_l = axes[0].get_legend_handles_labels()
    lines_r, labels_r = ax0_r.get_legend_handles_labels()
    axes[0].legend(lines_l + lines_r, labels_l + labels_r, loc="upper left", fontsize=8)
    _ = bars2

    # Panel 2: Side-by-side Grad-CAM (Shortcut CNN vs Robust CNN on ID image w/ watermark)
    vis = report["visual_payload"]
    sample_rgb = vis["sample_rgb"]
    shortcut_overlay = _overlay_cam_rgb(sample_rgb, vis["shortcut_cam"])
    robust_overlay = _overlay_cam_rgb(sample_rgb, vis["robust_cam"])
    sep = np.full((sample_rgb.shape[0], 4, 3), 255, dtype=np.uint8)
    triptych = np.concatenate([sample_rgb, sep, shortcut_overlay, sep, robust_overlay], axis=1)
    axes[1].imshow(triptych)
    axes[1].set_xticks([24, 76, 128])
    axes[1].set_xticklabels(["Input", "Shortcut CAM", "Robust CAM"], fontsize=8.5)
    axes[1].set_yticks([])
    sc_g = report["gradcam"]["shortcut"]
    rb_g = report["gradcam"]["robust"]
    axes[1].set_title(
        f"2. Grad-CAM Exposure\n"
        f"Shortcut Corner={sc_g['mean_corner_mass_ratio']:.2f} | Robust FG={rb_g['mean_fg_mass_ratio']:.2f}",
        fontsize=9.5,
    )

    # Panel 3: ID vs Shifted-Test Accuracy Trajectories
    sc_h = report["clever_hans"]["shortcut_history"]
    rb_h = report["clever_hans"]["robust_history"]
    epochs = np.arange(1, len(sc_h["val_id_acc"]) + 1)
    axes[2].plot(epochs, sc_h["val_id_acc"], "--", color="#d62728", label="Shortcut Val (ID)")
    axes[2].plot(epochs, sc_h["test_shift_acc"], "-", color="#d62728", lw=2.2, label="Shortcut Test (Shifted)")
    axes[2].plot(epochs, rb_h["val_id_acc"], "--", color="#2ca02c", label="Robust Val (ID)")
    axes[2].plot(epochs, rb_h["test_shift_acc"], "-", color="#2ca02c", lw=2.2, label="Robust Test (Shifted)")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("3. Clever Hans Collapse vs Robust CNN")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
    return fig


def run_image_classification_lab(
    config: ClassificationLabConfig | None = None,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute all 3 Station 04 experiments and return a deterministic structured report."""
    cfg = config or ClassificationLabConfig()

    # 1. Torchvision multi-scale backbone benchmark (always weights=None offline)
    backbones = benchmark_torchvision_backbones(
        input_size=cfg.backbone_input_size,
        seed=cfg.seed,
        latency_runs=1,
    )

    # 2. Controlled Clever Hans shortcut vs background-randomized training
    shortcut_train = generate_shortcut_dataset(
        cfg.n_train_per_class, mode="correlated", seed=cfg.seed + 1, image_size=cfg.image_size, watermark_size=cfg.watermark_size
    )
    robust_train = generate_shortcut_dataset(
        cfg.n_train_per_class, mode="randomized", seed=cfg.seed + 2, image_size=cfg.image_size, watermark_size=cfg.watermark_size
    )
    val_id = generate_shortcut_dataset(
        cfg.n_val_per_class, mode="correlated", seed=cfg.seed + 3, image_size=cfg.image_size, watermark_size=cfg.watermark_size
    )
    test_shift = generate_shortcut_dataset(
        cfg.n_shift_per_class, mode="swapped", seed=cfg.seed + 4, image_size=cfg.image_size, watermark_size=cfg.watermark_size
    )

    shortcut_run = train_inspection_cnn(
        shortcut_train, val_id, test_shift, config=cfg, seed=cfg.seed + 10, device=device
    )
    robust_run = train_inspection_cnn(
        robust_train, val_id, test_shift, config=cfg, seed=cfg.seed + 20, device=device
    )

    # 3. Genuine Grad-CAM attribution audit on correlated validation images
    shortcut_cam = evaluate_gradcam_attribution(shortcut_run["model"], val_id, max_samples=24)
    robust_cam = evaluate_gradcam_attribution(robust_run["model"], val_id, max_samples=24)

    return {
        "config": {
            "seed": cfg.seed,
            "image_size": cfg.image_size,
            "backbone_input_size": cfg.backbone_input_size,
            "epochs": cfg.epochs,
        },
        "backbones": backbones,
        "clever_hans": {
            "cnn_params": shortcut_run["params"],
            "shortcut_val_id_acc": shortcut_run["final_val_id_acc"],
            "shortcut_test_shift_acc": shortcut_run["final_test_shift_acc"],
            "shortcut_shift_drop": shortcut_run["shift_drop"],
            "robust_val_id_acc": robust_run["final_val_id_acc"],
            "robust_test_shift_acc": robust_run["final_test_shift_acc"],
            "robust_shift_drop": robust_run["shift_drop"],
            "shortcut_history": shortcut_run["history"],
            "robust_history": robust_run["history"],
        },
        "gradcam": {
            "shortcut": {
                "mean_fg_mass_ratio": shortcut_cam["mean_fg_mass_ratio"],
                "mean_corner_mass_ratio": shortcut_cam["mean_corner_mass_ratio"],
                "fg_to_corner_ratio": shortcut_cam["fg_to_corner_ratio"],
            },
            "robust": {
                "mean_fg_mass_ratio": robust_cam["mean_fg_mass_ratio"],
                "mean_corner_mass_ratio": robust_cam["mean_corner_mass_ratio"],
                "fg_to_corner_ratio": robust_cam["fg_to_corner_ratio"],
            },
        },
        "visual_payload": {
            "sample_rgb": val_id["images"][0],
            "sample_label": int(val_id["labels"][0]),
            "shortcut_cam": shortcut_cam["sample_cams"][0],
            "robust_cam": robust_cam["sample_cams"][0],
        },
        "models": {
            "shortcut": shortcut_run["model"],
            "robust": robust_run["model"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 06 / Station 04: Image Classification Backbones, Clever Hans Shortcuts & Grad-CAM"
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--epochs", type=int, default=14, help="Training epochs for CompactInspectionCNN")
    parser.add_argument("--backbone-size", type=int, default=128, help="Spatial input size for backbone benchmark")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic 3-panel plot")
    args = parser.parse_args(argv)

    cfg = ClassificationLabConfig(seed=args.seed, epochs=args.epochs, backbone_input_size=args.backbone_size)
    report = run_image_classification_lab(config=cfg)

    print("=== Track 06 / Station 04: Image Classification, Clever Hans & Grad-CAM ===")
    print("\n1) Torchvision Feature Pyramid & Backbone Benchmark (128x128, weights=None):")
    for name, stats in report["backbones"].items():
        print(
            f"  - {name:18s}: params={stats['params_m']:6.3f}M | GFLOPs={stats['gflops']:.4f} | "
            f"CPU={stats['cpu_latency_ms']:5.2f}ms | strides={stats['pyramid_strides']}"
        )

    ch = report["clever_hans"]
    print(f"\n2) Clever Hans Controlled Shortcut Experiment (CompactInspectionCNN, {ch['cnn_params']:,} params):")
    print(
        f"  - Shortcut CNN: Val(ID)={ch['shortcut_val_id_acc']:.3f} -> Test(Shifted)={ch['shortcut_test_shift_acc']:.3f} "
        f"(drop={ch['shortcut_shift_drop']:+.3f})"
    )
    print(
        f"  - Robust   CNN: Val(ID)={ch['robust_val_id_acc']:.3f} -> Test(Shifted)={ch['robust_test_shift_acc']:.3f} "
        f"(drop={ch['robust_shift_drop']:+.3f})"
    )

    gc = report["gradcam"]
    print("\n3) Grad-CAM Foreground vs Corner Watermark Attribution Mass:")
    print(
        f"  - Shortcut CNN: FG={gc['shortcut']['mean_fg_mass_ratio']:.3f} | "
        f"Corner={gc['shortcut']['mean_corner_mass_ratio']:.3f}"
    )
    print(
        f"  - Robust   CNN: FG={gc['robust']['mean_fg_mass_ratio']:.3f} | "
        f"Corner={gc['robust']['mean_corner_mass_ratio']:.3f}"
    )

    if args.out is not None:
        fig = plot_classification_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"\nSaved 3-panel diagnostic figure to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
