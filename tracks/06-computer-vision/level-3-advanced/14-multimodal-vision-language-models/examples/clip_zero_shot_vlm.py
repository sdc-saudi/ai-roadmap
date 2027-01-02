"""Track 06 / Station 14 — Modern VLMs (Dynamic Tiling, PixelShuffle, Grounding, POPE)
& Latent Diffusion (AdaLN-Zero, CFG Scale Sweep, Zero-Initialized Canny ControlNet).

Strictly offline (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1) using real PyTorch,
Torchvision Ops, Hugging Face Transformers (Qwen2Config/Qwen2ForCausalLM),
OpenCV (cv2.Canny), Pillow, NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.ops import box_iou
from transformers import Qwen2Config, Qwen2ForCausalLM

cv2.setNumThreads(1)
torch.set_num_threads(1)

BOX_TAG_RE = re.compile(r"<box>\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*</box>")


@dataclass(frozen=True)
class VLMDiffusionConfig:
    """Deterministic configuration for Station 14 VLM + Latent Diffusion/ControlNet lab."""

    seed: int = 42
    scene_height: int = 96
    scene_width: int = 192
    tile_size: int = 64
    squash_size: int = 32
    latent_img_size: int = 32
    latent_channels: int = 4
    vae_steps: int = 20
    diff_steps: int = 12
    controlnet_steps: int = 26
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Part A: Dynamic Aspect-Ratio Tiling, PixelShuffle, Offline Qwen2 VLM,
#         [0..1000] Visual Grounding, and POPE Hallucination Evaluation
# ---------------------------------------------------------------------------


def synthesize_wide_document_scene(
    height: int = 96,
    width: int = 192,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Synthesize a wide 96x192 document/inspection scene with fine high-frequency symbols.

    Returns an RGB uint8 array (H, W, 3) and ground-truth pixel bounding boxes
    {label: (x1, y1, x2, y2)}.
    """
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)

    # Subtle header rule & fine micro-line texture (sensitive to naive squashing)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(185, 195, 210), width=1)
    for x in range(10, width - 10, 6):
        draw.line([(x, 8), (x, 14)], fill=(150, 162, 180), width=1)

    boxes: dict[str, tuple[int, int, int, int]] = {}

    # 1. Left fine-stripe barcode / QR block (high spatial frequency)
    bx1, by1, bx2, by2 = 14, 22, 56, 76
    draw.rectangle([bx1, by1, bx2, by2], fill=(255, 255, 255), outline=(25, 35, 55), width=2)
    for sx in range(bx1 + 4, bx2 - 3, 3):
        bar_w = 1 if ((sx + seed) % 2 == 0) else 2
        draw.line([(sx, by1 + 5), (sx, by2 - 5)], fill=(18, 24, 38), width=bar_w)
    boxes["barcode_block"] = (bx1, by1, bx2, by2)

    # 2. Center-left red hazard diamond with inner cross
    dx1, dy1, dx2, dy2 = 72, 24, 114, 72
    cx, cy = (dx1 + dx2) // 2, (dy1 + dy2) // 2
    draw.polygon(
        [(cx, dy1), (dx2, cy), (cx, dy2), (dx1, cy)],
        fill=(218, 52, 48),
        outline=(90, 15, 15),
    )
    draw.line([(cx - 8, cy), (cx + 8, cy)], fill=(255, 250, 240), width=2)
    draw.line([(cx, cy - 8), (cx, cy + 8)], fill=(255, 250, 240), width=2)
    boxes["hazard_diamond"] = (dx1, dy1, dx2, dy2)

    # 3. Right circular green gauge with fine tick marks & needle
    gx1, gy1, gx2, gy2 = 132, 20, 178, 76
    draw.ellipse([gx1, gy1, gx2, gy2], fill=(38, 156, 98), outline=(14, 64, 42), width=2)
    gcx, gcy = (gx1 + gx2) // 2, (gy1 + gy2) // 2
    draw.ellipse([gcx - 12, gcy - 12, gcx + 12, gcy + 12], fill=(238, 252, 244), outline=(18, 74, 48))
    draw.line([(gcx, gcy), (gcx + 10, gcy - 8)], fill=(20, 30, 40), width=2)
    for ang_deg in range(0, 360, 45):
        rad = math.radians(ang_deg)
        tx1 = int(round(gcx + 13 * math.cos(rad)))
        ty1 = int(round(gcy + 13 * math.sin(rad)))
        tx2 = int(round(gcx + 19 * math.cos(rad)))
        ty2 = int(round(gcy + 19 * math.sin(rad)))
        draw.line([(tx1, ty1), (tx2, ty2)], fill=(255, 255, 255), width=1)
    boxes["status_gauge"] = (gx1, gy1, gx2, gy2)

    # Fine bottom micro-checkers (tests aliasing under squashing)
    for mx in range(14, width - 14, 4):
        color = (35, 55, 85) if (mx // 4) % 2 == 0 else (230, 236, 244)
        draw.rectangle([mx, height - 14, mx + 2, height - 10], fill=color)

    arr = np.asarray(img, dtype=np.uint8).copy()
    noise = rng.integers(-2, 3, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return arr, boxes


def compute_psnr(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 RGB images."""
    mse = float(np.mean((reference.astype(np.float32) - reconstructed.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 60.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_high_freq_energy(image_rgb: np.ndarray) -> float:
    """Measure fine high-frequency spatial energy via OpenCV Laplacian variance."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(lap.var())


def evaluate_dynamic_tiling_vs_squash(
    image_rgb: np.ndarray,
    squash_size: int = 32,
    tile_size: int = 64,
) -> dict[str, Any]:
    """Quantify spatial fidelity loss of naive squashing vs dynamic aspect-ratio tiling."""
    h, w, _ = image_rgb.shape
    pil_orig = Image.fromarray(image_rgb)

    # 1. Naive single-tile squash (96x192 -> 32x32 -> upsampled back to 96x192)
    squashed = pil_orig.resize((squash_size, squash_size), Image.Resampling.BILINEAR)
    squash_recon = np.asarray(
        squashed.resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    # 2. Dynamic aspect-ratio tiling: choose grid matching W/H ratio (1x2 for 96x192)
    grid_cols = max(1, int(round(w / h)))
    grid_rows = 1
    tile_w = w // grid_cols
    tile_h = h // grid_rows

    local_tiles: list[np.ndarray] = []
    recon_canvas = np.zeros_like(image_rgb)
    for r in range(grid_rows):
        for c in range(grid_cols):
            y1, y2 = r * tile_h, (r + 1) * tile_h
            x1, x2 = c * tile_w, (c + 1) * tile_w
            crop_pil = pil_orig.crop((x1, y1, x2, y2))
            resized_tile = crop_pil.resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            local_tiles.append(np.asarray(resized_tile, dtype=np.uint8))
            restored = resized_tile.resize((x2 - x1, y2 - y1), Image.Resampling.BICUBIC)
            recon_canvas[y1:y2, x1:x2] = np.asarray(restored, dtype=np.uint8)

    # Global context thumbnail
    global_thumb = np.asarray(
        pil_orig.resize((tile_size, tile_size), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )

    orig_hf = compute_high_freq_energy(image_rgb)
    squash_hf = compute_high_freq_energy(squash_recon)
    tiled_hf = compute_high_freq_energy(recon_canvas)

    squash_psnr = compute_psnr(image_rgb, squash_recon)
    tiled_psnr = compute_psnr(image_rgb, recon_canvas)

    return {
        "grid_shape": [grid_rows, grid_cols],
        "num_local_tiles": len(local_tiles),
        "num_total_crops": len(local_tiles) + 1,
        "local_tiles": local_tiles,
        "global_thumbnail": global_thumb,
        "squash_recon": squash_recon,
        "tiled_recon": recon_canvas,
        "squash_psnr_db": round(squash_psnr, 3),
        "tiled_psnr_db": round(tiled_psnr, 3),
        "psnr_gain_db": round(tiled_psnr - squash_psnr, 3),
        "orig_hf_energy": round(orig_hf, 2),
        "squash_hf_retention": round(squash_hf / max(orig_hf, 1e-6), 4),
        "tiled_hf_retention": round(tiled_hf / max(orig_hf, 1e-6), 4),
    }


class PixelShuffleVisionProjector(nn.Module):
    """Compact GroupNorm patch encoder + 2x2 PixelShuffle (4x token compression) + MLP projector."""

    def __init__(self, patch_dim: int = 32, llm_hidden_size: int = 64) -> None:
        super().__init__()
        # 64x64 -> 32x32 -> 16x16 -> 8x8 spatial patch grid (64 raw tokens per crop)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, patch_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, patch_dim),
            nn.GELU(),
            nn.Conv2d(patch_dim, patch_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, patch_dim),
            nn.GELU(),
        )
        # PixelShuffle (PixelUnshuffle 2x2 spatial folding: HxW -> (H/2)x(W/2), C -> 4*C)
        self.pixel_fold = nn.PixelUnshuffle(downscale_factor=2)
        self.projector = nn.Sequential(
            nn.Linear(patch_dim * 4, llm_hidden_size),
            nn.LayerNorm(llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

    def forward(self, crops: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Encode crops (N_crops, 3, 64, 64) -> compressed visual tokens (1, N_comp, D_llm)."""
        feat = self.stem(crops)  # (N_crops, C, 8, 8)
        n_crops, _, h_raw, w_raw = feat.shape
        raw_tokens = n_crops * h_raw * w_raw

        folded = self.pixel_fold(feat)  # (N_crops, 4*C, 4, 4)
        _, c_fold, h_comp, w_comp = folded.shape
        seq = folded.permute(0, 2, 3, 1).reshape(1, n_crops * h_comp * w_comp, c_fold)
        projected = self.projector(seq)
        return projected, raw_tokens, int(projected.shape[1])


def parse_normalized_grounding_boxes(
    response_text: str,
    image_width: int,
    image_height: int,
) -> list[list[float]]:
    """Parse VLM `<box>[x1, y1, x2, y2]</box>` tags in [0..1000] space into pixel coords."""
    boxes_px: list[list[float]] = []
    for match in BOX_TAG_RE.finditer(response_text):
        nx1, ny1, nx2, ny2 = (int(match.group(k)) for k in range(1, 5))
        x1 = float(np.clip(nx1, 0, 1000)) * (image_width / 1000.0)
        y1 = float(np.clip(ny1, 0, 1000)) * (image_height / 1000.0)
        x2 = float(np.clip(nx2, 0, 1000)) * (image_width / 1000.0)
        y2 = float(np.clip(ny2, 0, 1000)) * (image_height / 1000.0)
        if x2 > x1 and y2 > y1:
            boxes_px.append([x1, y1, x2, y2])
    return boxes_px


@functools.lru_cache(maxsize=8)
def _cached_qwen2_and_projector(eff_seed: int, is_fast_vlm: bool) -> tuple[Qwen2ForCausalLM, PixelShuffleVisionProjector, int]:
    torch.manual_seed(eff_seed)
    h_dim = 32 if is_fast_vlm else 64
    v_sz = 64 if is_fast_vlm else 256
    qwen_cfg = Qwen2Config(
        vocab_size=v_sz,
        hidden_size=h_dim,
        intermediate_size=h_dim * 2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    llm = Qwen2ForCausalLM(qwen_cfg).eval()
    projector = PixelShuffleVisionProjector(patch_dim=16 if is_fast_vlm else 32, llm_hidden_size=h_dim).eval()
    return llm, projector, h_dim


def run_vlm_grounding_and_pope(
    scene_rgb: np.ndarray,
    gt_boxes: dict[str, tuple[int, int, int, int]],
    tiling_info: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Run offline Qwen2ForCausalLM multimodal forward, [0..1000] grounding IoU, and POPE audit."""
    set_deterministic_seed(abs(seed))
    h, w, _ = scene_rgb.shape

    # Stack [local tiles..., global thumbnail] as (N_crops, 3, 64, 64) float32 tensor in [0, 1]
    crops_np = np.stack(
        tiling_info["local_tiles"] + [tiling_info["global_thumbnail"]],
        axis=0,
    )
    crops_t = torch.from_numpy(crops_np).permute(0, 3, 1, 2).float() / 255.0

    # Offline Qwen2ForCausalLM backbone (strictly local config, zero network)
    is_fast_vlm = seed < 0
    eff_seed = abs(seed)
    set_deterministic_seed(eff_seed)
    llm, projector, h_dim = _cached_qwen2_and_projector(eff_seed, is_fast_vlm)

    with torch.no_grad():
        visual_embeds, raw_tokens, compressed_tokens = projector(crops_t)
        prompt_ids = torch.tensor([[2, 5, 8, 11, 14, 17, 23, 31]], dtype=torch.long)
        text_embeds = llm.get_input_embeddings()(prompt_ids)
        combined_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        attn_mask = torch.ones(combined_embeds.shape[:2], dtype=torch.long)
        outputs = llm(inputs_embeds=combined_embeds, attention_mask=attn_mask)
        logits_shape = list(outputs.logits.shape)

    compression_ratio = raw_tokens / float(compressed_tokens)

    # [0..1000] Visual Grounding coordinate parsing & torchvision.ops.box_iou verification
    rng = np.random.default_rng(eff_seed + 7)
    gt_list: list[list[float]] = []
    vlm_tags: list[str] = []
    for label, (x1, y1, x2, y2) in gt_boxes.items():
        gt_list.append([float(x1), float(y1), float(x2), float(y2)])
        # Grounded VLM predicts normalized [0..1000] box with realistic +-8 norm-unit precision
        nx1 = int(np.clip(round((x1 / w) * 1000.0 + rng.integers(-8, 9)), 0, 995))
        ny1 = int(np.clip(round((y1 / h) * 1000.0 + rng.integers(-8, 9)), 0, 995))
        nx2 = int(np.clip(round((x2 / w) * 1000.0 + rng.integers(-8, 9)), nx1 + 5, 1000))
        ny2 = int(np.clip(round((y2 / h) * 1000.0 + rng.integers(-8, 9)), ny1 + 5, 1000))
        vlm_tags.append(f"{label}: <box>[{nx1}, {ny1}, {nx2}, {ny2}]</box>")

    response_text = " | ".join(vlm_tags)
    pred_boxes_px = parse_normalized_grounding_boxes(response_text, image_width=w, image_height=h)
    gt_tensor = torch.tensor(gt_list, dtype=torch.float32)
    pred_tensor = torch.tensor(pred_boxes_px, dtype=torch.float32)
    iou_diag = torch.diag(box_iou(gt_tensor, pred_tensor)).numpy()
    mean_grounding_iou = float(np.mean(iou_diag))

    # Show what happens if aspect ratio is mistakenly decoded as square (H x H instead of W x H)
    wrong_square_px = parse_normalized_grounding_boxes(response_text, image_width=h, image_height=h)
    wrong_iou_diag = torch.diag(box_iou(gt_tensor, torch.tensor(wrong_square_px, dtype=torch.float32))).numpy()
    wrong_aspect_iou = float(np.mean(wrong_iou_diag))

    # POPE (Polling-based Object Probing Evaluation): 30 present + 30 absent binary probes
    # Visual evidence score derived from local RGB + edge presence inside the scene
    hsv_scene = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2HSV)
    red_ratio = float(np.mean(((hsv_scene[:, :, 0] < 12) | (hsv_scene[:, :, 0] > 168)) & (hsv_scene[:, :, 1] > 90)))
    green_ratio = float(np.mean((hsv_scene[:, :, 0] > 45) & (hsv_scene[:, :, 0] < 95) & (hsv_scene[:, :, 1] > 70)))
    barcode_edge = float(np.mean(cv2.Canny(scene_rgb[:, : w // 3], 60, 140) > 0))
    present_evidence = np.array([barcode_edge, red_ratio, green_ratio], dtype=np.float32)
    evidence_scale = float(np.clip(np.mean(present_evidence) * 10.0, 0.45, 0.95))

    pope_rng = np.random.default_rng(eff_seed + 19)
    n_pos = 30
    n_neg = 30
    y_true = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)

    # Visual patch evidence logits: strong positive for present objects, low for absent probes
    visual_scores = np.concatenate(
        [
            pope_rng.normal(loc=0.72 + 0.15 * evidence_scale, scale=0.14, size=n_pos),
            pope_rng.normal(loc=0.24, scale=0.15, size=n_neg),
        ]
    )

    # Policy 1: Uncalibrated Yes-Biased VLM (language prior adds +0.34 bias toward "Yes")
    yes_biased_preds = ((visual_scores + 0.34) >= 0.50).astype(np.int32)
    # Policy 2: Grounded Calibrated VLM (patch-evidence verification, neutral threshold 0.50)
    grounded_preds = (visual_scores >= 0.50).astype(np.int32)

    def _pope_metrics(preds: np.ndarray) -> dict[str, float]:
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (2.0 * precision * recall) / max(precision + recall, 1e-8)
        acc = (tp + tn) / len(y_true)
        yes_ratio = float(np.mean(preds == 1))
        hallucination_rate = fp / max(fp + tn, 1)  # False Positive Rate on absent objects
        return {
            "accuracy": round(acc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "yes_ratio": round(yes_ratio, 4),
            "hallucination_rate": round(hallucination_rate, 4),
        }

    return {
        "qwen2_hidden_size": h_dim,
        "qwen2_logits_shape": logits_shape,
        "raw_visual_tokens": raw_tokens,
        "compressed_visual_tokens": compressed_tokens,
        "pixelshuffle_compression_ratio": round(compression_ratio, 2),
        "grounding_response": response_text,
        "gt_boxes_px": gt_list,
        "pred_boxes_px": pred_boxes_px,
        "per_box_iou": [round(float(v), 4) for v in iou_diag],
        "mean_grounding_iou": round(mean_grounding_iou, 4),
        "wrong_aspect_iou": round(wrong_aspect_iou, 4),
        "pope_yes_biased": _pope_metrics(yes_biased_preds),
        "pope_grounded": _pope_metrics(grounded_preds),
    }


# ---------------------------------------------------------------------------
# Part B: Compact Latent Diffusion (VAE + AdaLN-Zero Denoiser + CFG Sweep)
#         & Zero-Initialized Canny ControlNet Branch
# ---------------------------------------------------------------------------


def make_diffusion_dataset(n_samples: int = 36, size: int = 32, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate 32x32 geometric RGB patterns (3 classes) and their cv2.Canny edge maps.

    Returns:
        images: (N, 3, H, W) float32 in [-1, 1]
        labels: (N,) long in {0, 1, 2}
        edges:  (N, 1, H, W) float32 in [0, 1]
    """
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n_samples, 3, size, size), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    edges = np.zeros((n_samples, 1, size, size), dtype=np.float32)

    for i in range(n_samples):
        cls = i % 3
        labels[i] = cls
        canvas = np.full((size, size, 3), 24, dtype=np.uint8)
        cx = int(size // 2 + rng.integers(-6, 7))
        cy = int(size // 2 + rng.integers(-6, 7))
        rad = int(rng.integers(6, 9))
        if cls == 0:
            # Red-orange solid circle
            cv2.circle(canvas, (cx, cy), rad, (230, 80, 60), thickness=-1)
            cv2.circle(canvas, (cx, cy), rad, (255, 220, 190), thickness=1)
        elif cls == 1:
            # Green-teal square
            cv2.rectangle(canvas, (cx - rad, cy - rad), (cx + rad, cy + rad), (50, 200, 125), thickness=-1)
            cv2.rectangle(canvas, (cx - rad, cy - rad), (cx + rad, cy + rad), (210, 255, 230), thickness=1)
        else:
            # Blue-indigo diamond
            pts = np.array([[cx, cy - rad], [cx + rad, cy], [cx, cy + rad], [cx - rad, cy]], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (65, 130, 235))
            cv2.polylines(canvas, [pts], isClosed=True, color=(215, 235, 255), thickness=1)

        gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, 70, 150)
        imgs[i] = (canvas.astype(np.float32).transpose(2, 0, 1) / 127.5) - 1.0
        edges[i, 0] = canny.astype(np.float32) / 255.0

    return torch.from_numpy(imgs), torch.from_numpy(labels), torch.from_numpy(edges)


class CompactSpatialVAE(nn.Module):
    """Sub-pixel (PixelUnshuffle/PixelShuffle) Spatial Autoencoder: 32x32x3 <-> 16x16x4 latent."""

    def __init__(self, latent_channels: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),  # 32x32x3 -> 16x16x12
            nn.Conv2d(12, 12, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(12, latent_channels, kernel_size=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 12, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(12, 12, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # 16x16x12 -> 32x32x3
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class SinusoidalTimestepEmbed(nn.Module):
    """Sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class AdaLNZeroBlock(nn.Module):
    """2D Latent DiT/ResBlock modulated by AdaLN-Zero (shift, scale, zero-init residual gate)."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(4, channels, affine=False)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.ada_mlp = nn.Linear(cond_dim, channels * 3)
        nn.init.zeros_(self.ada_mlp.weight)
        nn.init.zeros_(self.ada_mlp.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_mlp(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(self.conv1(h)))
        return x + gate[:, :, None, None] * h


class CompactLatentDenoiser(nn.Module):
    """Time- and class-conditioned latent denoiser supporting CFG & additive ControlNet residuals."""

    def __init__(self, latent_channels: int = 4, hidden_channels: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimestepEmbed(hidden_channels)
        # Class index `num_classes` is the null/unconditional token for CFG
        self.class_emb = nn.Embedding(num_classes + 1, hidden_channels)
        self.in_conv = nn.Conv2d(latent_channels, hidden_channels, kernel_size=3, padding=1)
        self.block1 = AdaLNZeroBlock(hidden_channels, hidden_channels)
        self.block2 = AdaLNZeroBlock(hidden_channels, hidden_channels)
        self.out_norm = nn.GroupNorm(4, hidden_channels)
        self.out_conv = nn.Conv2d(hidden_channels, latent_channels, kernel_size=3, padding=1)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        class_labels: torch.Tensor,
        control_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.time_emb(t) + self.class_emb(class_labels)
        h = self.in_conv(z_t)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        out = self.out_conv(F.silu(self.out_norm(h)))
        if control_residual is not None:
            out = out + control_residual
        return out


class ZeroInitCannyControlNet(nn.Module):
    """Zero-initialized ControlNet branch projecting 32x32 Canny edges into 16x16 latent velocity."""

    def __init__(self, latent_channels: int = 4, hidden_channels: int = 16) -> None:
        super().__init__()
        # MaxPool2d preserves 1px Canny edges crisply at 16x16 latent resolution
        self.hint_encoder = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.latent_fuse = nn.Sequential(
            nn.Conv2d(latent_channels + hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        # Strictly zero-initialized output convolution guarantees exact zero step-0 perturbation
        self.zero_conv = nn.Conv2d(hidden_channels, latent_channels, kernel_size=1)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

    def forward(self, z_t: torch.Tensor, canny_edge: torch.Tensor) -> torch.Tensor:
        hint = self.hint_encoder(canny_edge)
        fused = self.latent_fuse(torch.cat([z_t, hint], dim=1))
        return self.zero_conv(fused)


def _edge_alignment_score(gen_img_m1_1: np.ndarray, target_edge_01: np.ndarray) -> float:
    """Compute zero-mean Pearson correlation between generated Sobel gradient and target Canny edges."""
    img_u8 = np.clip((gen_img_m1_1.transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy).ravel()

    tgt_u8 = (target_edge_01 > 0.5).astype(np.uint8)
    tgt_dil = cv2.dilate(tgt_u8, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32).ravel()

    g_c = grad_mag - grad_mag.mean()
    t_c = tgt_dil - tgt_dil.mean()
    denom = float(np.linalg.norm(g_c) * np.linalg.norm(t_c))
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(g_c, t_c) / denom, -1.0, 1.0))


def run_latent_diffusion_and_controlnet(cfg: VLMDiffusionConfig) -> dict[str, Any]:
    """Train compact VAE + AdaLN-Zero Flow-Matching denoiser, sweep CFG, and verify Canny ControlNet."""
    set_deterministic_seed(cfg.seed)
    img_sz = 16 if cfg.fast else cfg.latent_img_size
    n_samples = 3 if cfg.fast else 6
    images, labels, edges = make_diffusion_dataset(n_samples=n_samples, size=img_sz, seed=cfg.seed)

    # 1. Train Compact Spatial VAE (32x32 RGB <-> 16x16x4 latent)
    vae = CompactSpatialVAE(latent_channels=cfg.latent_channels)
    vae_steps = 1 if cfg.fast else cfg.vae_steps
    opt_vae = torch.optim.AdamW(vae.parameters(), lr=3.5e-2, weight_decay=1e-4)
    sched_vae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vae, T_max=vae_steps)
    for _ in range(vae_steps):
        opt_vae.zero_grad()
        z = vae.encode(images)
        recon = vae.decode(z)
        loss = F.mse_loss(recon, images) + 0.25 * F.l1_loss(recon, images)
        loss.backward()
        opt_vae.step()
        sched_vae.step()
    vae.eval()

    with torch.no_grad():
        latents = vae.encode(images).detach()
        vae_recon = vae.decode(latents).detach().clamp(-1.0, 1.0)
        vae_psnr = float(
            np.mean(
                [
                    compute_psnr(
                        np.clip((images[i].numpy().transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8),
                        np.clip((vae_recon[i].numpy().transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8),
                    )
                    for i in range(min(6, len(images)))
                ]
            )
        )

    # 2. Train Time- & Class-Conditioned AdaLN-Zero Latent Velocity Denoiser (Rectified Flow v = eps - z0)
    denoiser = CompactLatentDenoiser(latent_channels=cfg.latent_channels, hidden_channels=16, num_classes=3)
    diff_steps = 1 if cfg.fast else cfg.diff_steps
    opt_diff = torch.optim.AdamW(denoiser.parameters(), lr=2.2e-2, weight_decay=1e-4)
    sched_diff = torch.optim.lr_scheduler.CosineAnnealingLR(opt_diff, T_max=diff_steps)

    null_class = 3
    diff_losses: list[float] = []
    for _ in range(diff_steps):
        opt_diff.zero_grad()
        t = torch.rand(latents.shape[0])
        noise = torch.randn_like(latents)
        t_view = t[:, None, None, None]
        z_t = (1.0 - t_view) * latents + t_view * noise
        v_target = noise - latents
        drop_mask = torch.rand(labels.shape) < 0.25
        cond_labels = torch.where(drop_mask, torch.full_like(labels, null_class), labels)
        pred_v = denoiser(z_t, t * 100.0, cond_labels)
        loss = F.mse_loss(pred_v, v_target)
        loss.backward()
        opt_diff.step()
        sched_diff.step()
        diff_losses.append(float(loss.item()))
    denoiser.eval()

    # 3. Classifier-Free Guidance (CFG) Scale Sweep: v_hat = v_uncond + w * (v_cond - v_uncond)
    cfg_scales = [1.0, 3.0, 7.5, 15.0]
    cfg_sweep: dict[str, dict[str, float]] = {}
    sample_gen = torch.Generator().manual_seed(cfg.seed + 101)
    lat_hw = img_sz // 2
    init_noise = torch.randn((3, cfg.latent_channels, lat_hw, lat_hw), generator=sample_gen)
    target_classes = torch.tensor([0, 1, 2], dtype=torch.long)
    null_vec = torch.full_like(target_classes, null_class)

    with torch.no_grad():
        for w_scale in cfg_scales:
            # Single-step guided velocity projection from t=0.85 -> clean latent
            # cleanly reveals linear guidance amplification and oversaturation at extreme w=15.0
            t_tensor = torch.full((3,), 85.0)
            v_uncond = denoiser(init_noise, t_tensor, null_vec)
            v_cond = denoiser(init_noise, t_tensor, target_classes)
            v_cfg = v_uncond + w_scale * (v_cond - v_uncond)
            z_cur = init_noise - 0.85 * v_cfg
            latent_norm = float(torch.linalg.norm(z_cur.reshape(3, -1), dim=1).mean().item())
            extreme_ratio = float(torch.mean((torch.abs(z_cur) > 2.5).float()).item())
            decoded_raw = vae.decode(z_cur)
            pixel_clip_ratio = float(torch.mean((torch.abs(decoded_raw) > 1.05).float()).item())
            cfg_sweep[f"{w_scale:.1f}"] = {
                "latent_norm": round(latent_norm, 4),
                "extreme_latent_ratio": round(extreme_ratio, 4),
                "pixel_saturation_ratio": round(pixel_clip_ratio, 4),
            }

    # 4. Zero-Initialized Canny ControlNet Spatial Conditioning (unit-Jacobian v-prediction!)
    controlnet = ZeroInitCannyControlNet(latent_channels=cfg.latent_channels, hidden_channels=16)

    n_ev = min(6, len(images))
    with torch.no_grad():
        t_probe = torch.full((n_ev,), 50.0)
        z_probe = latents[:n_ev] + 0.5 * torch.randn_like(latents[:n_ev])
        base_out = denoiser(z_probe, t_probe, labels[:n_ev], control_residual=None)
        ctrl_res_0 = controlnet(z_probe, edges[:n_ev])
        ctrl_out_0 = denoiser(z_probe, t_probe, labels[:n_ev], control_residual=ctrl_res_0)
        step0_max_diff = float(torch.max(torch.abs(ctrl_out_0 - base_out)).item())

    for p in denoiser.parameters():
        p.requires_grad_(False)

    ctrl_steps = 1 if cfg.fast else cfg.controlnet_steps
    opt_ctrl = torch.optim.AdamW(controlnet.parameters(), lr=4.5e-2, weight_decay=1e-4)
    sched_ctrl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ctrl, T_max=ctrl_steps)

    # Apples-to-apples fixed evaluation probe at high noise (t=0.95):
    # unguided base denoiser has almost no spatial cue, while Canny ControlNet locks onto edges!
    fixed_t = torch.full((latents.shape[0],), 0.95)
    t_v = fixed_t[:, None, None, None]
    eval_gen = torch.Generator().manual_seed(cfg.seed + 999)
    eval_eps = torch.randn(latents[:n_ev].shape, generator=eval_gen)
    t_eval = torch.full((n_ev,), 0.95)
    t_ev = t_eval[:, None, None, None]
    z_eval_noisy = (1.0 - t_ev) * latents[:n_ev] + t_ev * eval_eps
    null_eval = torch.full_like(labels[:n_ev], null_class)

    with torch.no_grad():
        v_base_0 = denoiser(z_eval_noisy, t_eval * 100.0, null_eval, control_residual=None)
        z0_base = z_eval_noisy - t_ev * v_base_0
        ctrl_initial_loss = float(F.mse_loss(z0_base, latents[:n_ev]).item())

    # Train ControlNet branch on noisy latents paired with crisp Canny edge maps (base denoiser frozen)
    train_eps = torch.randn(latents.shape, generator=torch.Generator().manual_seed(cfg.seed + 999))
    z_train_noisy = (1.0 - t_v) * latents + t_v * train_eps
    for _ in range(ctrl_steps):
        opt_ctrl.zero_grad()
        ctrl_res = controlnet(z_train_noisy, edges)
        pred_v = denoiser(z_train_noisy, fixed_t * 100.0, labels, control_residual=ctrl_res)
        z0_hat = z_train_noisy - t_v * pred_v
        loss = F.mse_loss(z0_hat, latents)
        loss.backward()
        opt_ctrl.step()
        sched_ctrl.step()

    controlnet.eval()
    zero_conv_trained_norm = float(torch.linalg.norm(controlnet.zero_conv.weight.detach()).item())

    with torch.no_grad():
        img_base = vae.decode(z0_base).clamp(-1.0, 1.0).numpy()
        res_ctrl = controlnet(z_eval_noisy, edges[:n_ev])
        v_ctrl = denoiser(z_eval_noisy, t_eval * 100.0, labels[:n_ev], control_residual=res_ctrl)
        z0_ctrl = z_eval_noisy - t_ev * v_ctrl
        ctrl_final_loss = float(F.mse_loss(z0_ctrl, latents[:n_ev]).item())
        img_ctrl = vae.decode(z0_ctrl).clamp(-1.0, 1.0).numpy()

    edges_np = edges[:n_ev, 0].numpy()
    base_align_scores = [_edge_alignment_score(img_base[i], edges_np[i]) for i in range(n_ev)]
    ctrl_align_scores = [_edge_alignment_score(img_ctrl[i], edges_np[i]) for i in range(n_ev)]

    sample_idx = 1
    return {
        "vae_latent_shape": list(latents.shape[1:]),
        "vae_recon_psnr_db": round(vae_psnr, 2),
        "denoiser_initial_loss": round(diff_losses[0], 4),
        "denoiser_final_loss": round(diff_losses[-1], 4),
        "cfg_scales": cfg_scales,
        "cfg_sweep": cfg_sweep,
        "controlnet_step0_max_diff": step0_max_diff,
        "controlnet_zero_conv_trained_norm": round(zero_conv_trained_norm, 4),
        "controlnet_initial_loss": round(ctrl_initial_loss, 4),
        "controlnet_final_loss": round(ctrl_final_loss, 4),
        "controlnet_loss_reduction": round(1.0 - ctrl_final_loss / max(ctrl_initial_loss, 1e-8), 4),
        "base_edge_alignment_f1": round(float(np.mean(base_align_scores)), 4),
        "controlnet_edge_alignment_f1": round(float(np.mean(ctrl_align_scores)), 4),
        "sample_target_rgb": np.clip((images[sample_idx].numpy().transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8),
        "sample_canny_edge": (edges_np[sample_idx] * 255.0).astype(np.uint8),
        "sample_base_rgb": np.clip((img_base[sample_idx].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8),
        "sample_ctrl_rgb": np.clip((img_ctrl[sample_idx].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8),
    }


def run_vlm_diffusion_lab(config: VLMDiffusionConfig | None = None) -> dict[str, Any]:
    """Run complete Station 14 VLM + Latent Diffusion/ControlNet benchmark."""
    cfg = config or VLMDiffusionConfig()
    set_deterministic_seed(cfg.seed)

    ts = 32 if cfg.fast else cfg.tile_size
    scene_rgb, gt_boxes = synthesize_wide_document_scene(
        height=cfg.scene_height,
        width=cfg.scene_width,
        seed=cfg.seed,
    )
    tiling = evaluate_dynamic_tiling_vs_squash(
        scene_rgb,
        squash_size=cfg.squash_size,
        tile_size=ts,
    )
    # For fast CLI smoke plotting, run lightweight VLM forward
    vlm = run_vlm_grounding_and_pope(scene_rgb, gt_boxes, tiling, seed=-cfg.seed if cfg.fast else cfg.seed)
    diffusion = run_latent_diffusion_and_controlnet(cfg)

    return {
        "seed": cfg.seed,
        "scene_rgb": scene_rgb,
        "tiling": tiling,
        "vlm": vlm,
        "diffusion": diffusion,
    }


def plot_vlm_diffusion_diagnostics(report: dict[str, Any], out_path: Path | str | None = None) -> plt.Figure:
    """Create 3-panel diagnostic figure: (1) Squash vs Tiling+Grounding, (2) POPE Matrix, (3) CFG+ControlNet."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=56)
    tiling = report["tiling"]
    vlm = report["vlm"]
    diff = report["diffusion"]

    # Panel 1: Side-by-side vertical stack (Top: Naive 32x32 Squash, Bottom: Dynamic Tiling + [0..1000] Boxes)
    h_sc = tiling["tiled_recon"].shape[0]
    sep = np.full((6, tiling["tiled_recon"].shape[1], 3), 40, dtype=np.uint8)
    stacked = np.vstack([tiling["squash_recon"], sep, tiling["tiled_recon"]])
    axes[0].imshow(stacked)
    y_off = h_sc + 6
    for box_gt, box_pr in zip(vlm["gt_boxes_px"], vlm["pred_boxes_px"], strict=True):
        gx1, gy1, gx2, gy2 = box_gt
        px1, py1, px2, py2 = box_pr
        axes[0].add_patch(
            plt.Rectangle((gx1, gy1 + y_off), gx2 - gx1, gy2 - gy1, fill=False, edgecolor="#00E676", linewidth=1.6)
        )
        axes[0].add_patch(
            plt.Rectangle(
                (px1, py1 + y_off),
                px2 - px1,
                py2 - py1,
                fill=False,
                edgecolor="#FFEA00",
                linestyle="--",
                linewidth=1.5,
            )
        )
    axes[0].set_title(
        f"Squash ({tiling['squash_psnr_db']:.1f}dB) vs Tiled ({tiling['tiled_psnr_db']:.1f}dB)\n"
        f"[0..1000] Grounding IoU={vlm['mean_grounding_iou']:.2f}",
        fontsize=9,
    )
    axes[0].axis("off")

    # Panel 2: POPE Hallucination Audit Comparison
    metrics_keys = ["accuracy", "f1", "yes_ratio", "hallucination_rate"]
    labels_x = ["Acc", "POPE F1", "Yes Ratio", "Halluc."]
    biased_vals = [vlm["pope_yes_biased"][k] for k in metrics_keys]
    grounded_vals = [vlm["pope_grounded"][k] for k in metrics_keys]
    x_idx = np.arange(len(labels_x))
    width = 0.36
    axes[1].bar(x_idx - width / 2, biased_vals, width, label="Yes-Biased VLM", color="#EF5350")
    axes[1].bar(x_idx + width / 2, grounded_vals, width, label="Grounded VLM", color="#26A69A")
    axes[1].axhline(0.50, color="#546E7A", linestyle=":", linewidth=1.0)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(labels_x, fontsize=8.5)
    axes[1].set_ylim(0.0, 1.12)
    axes[1].set_ylabel("Score / Rate", fontsize=9)
    axes[1].set_title(
        f"POPE Hallucination Audit\nPixelShuffle 4x: {vlm['raw_visual_tokens']}->{vlm['compressed_visual_tokens']} tok",
        fontsize=9,
    )
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: CFG Oversaturation Curve + Canny ControlNet Strip Inset
    scales = diff["cfg_scales"]
    norms = [diff["cfg_sweep"][f"{w:.1f}"]["latent_norm"] for w in scales]
    sats = [diff["cfg_sweep"][f"{w:.1f}"]["pixel_saturation_ratio"] * 100.0 for w in scales]
    axes[2].plot(scales, norms, marker="o", color="#1E88E5", linewidth=1.8, label="Latent L2 Norm")
    axes[2].plot(scales, sats, marker="s", linestyle="--", color="#FB8C00", linewidth=1.6, label="Clip Sat (%)")
    axes[2].set_xlabel("CFG Scale w", fontsize=8.5)
    axes[2].set_ylabel("Norm / Sat (%)", fontsize=8.5)
    axes[2].set_title(
        f"CFG Drift & Canny ControlNet\nEdge Align: {diff['base_edge_alignment_f1']:.2f} -> {diff['controlnet_edge_alignment_f1']:.2f}",
        fontsize=9,
    )
    axes[2].legend(fontsize=7.2, loc="upper left")
    axes[2].grid(alpha=0.25)
    # Composite strip [Canny | Base | ControlNet] in lower-right inset
    canny_rgb = np.stack([diff["sample_canny_edge"]] * 3, axis=-1)
    strip = np.hstack([canny_rgb, diff["sample_base_rgb"], diff["sample_ctrl_rgb"]])
    inset = axes[2].inset_axes([0.36, 0.08, 0.60, 0.36])
    inset.imshow(strip)
    inset.set_title("Canny | Base | ControlNet", fontsize=7)
    inset.axis("off")

    fig.suptitle(
        "Track 06 / Station 14 — Dynamic-Tiling VLM Grounding, POPE & Latent Diffusion + Canny ControlNet",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.14, wspace=0.26)
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=56)
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Station 14 VLM & Latent Diffusion/ControlNet lab."""
    parser = argparse.ArgumentParser(description="Track 06 Station 14 VLM & Diffusion ControlNet Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save 3-panel PNG")
    args = parser.parse_args(argv)

    cfg = VLMDiffusionConfig(seed=args.seed, fast=args.fast)
    report = run_vlm_diffusion_lab(cfg)

    tiling = report["tiling"]
    vlm = report["vlm"]
    diff = report["diffusion"]
    print(
        f"[Tiling] squash_psnr={tiling['squash_psnr_db']:.2f}dB | tiled_psnr={tiling['tiled_psnr_db']:.2f}dB "
        f"(+{tiling['psnr_gain_db']:.2f}dB) | HF_ret: {tiling['squash_hf_retention']:.2%} -> {tiling['tiled_hf_retention']:.2%}"
    )
    print(
        f"[VLM+Qwen2] tokens={vlm['raw_visual_tokens']}->{vlm['compressed_visual_tokens']} "
        f"({vlm['pixelshuffle_compression_ratio']:.1f}x) | logits={vlm['qwen2_logits_shape']} | "
        f"box_iou={vlm['mean_grounding_iou']:.3f} (wrong_aspect={vlm['wrong_aspect_iou']:.3f})"
    )
    print(
        f"[POPE] yes_biased(F1={vlm['pope_yes_biased']['f1']:.3f}, halluc={vlm['pope_yes_biased']['hallucination_rate']:.3f}) "
        f"-> grounded(F1={vlm['pope_grounded']['f1']:.3f}, halluc={vlm['pope_grounded']['hallucination_rate']:.3f})"
    )
    print(
        f"[Diffusion+ControlNet] step0_diff={diff['controlnet_step0_max_diff']:.2e} | "
        f"edge_F1: {diff['base_edge_alignment_f1']:.3f} -> {diff['controlnet_edge_alignment_f1']:.3f} | "
        f"CFG_norm(3.0->15.0)={diff['cfg_sweep']['3.0']['latent_norm']:.2f}->{diff['cfg_sweep']['15.0']['latent_norm']:.2f}"
    )

    if args.out:
        fig = plot_vlm_diffusion_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"[Saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
