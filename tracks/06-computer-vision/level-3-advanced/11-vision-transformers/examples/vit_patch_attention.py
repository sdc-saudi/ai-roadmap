"""Offline Vision Transformer (ViT), Masked Autoencoder (MAE), and PatchCore Anomaly Detection Lab.

Track 06 — Level 3 — Station 11: Vision Transformers (ViT), Self-Supervised MAE & PatchCore.
Implements:
1. Real multi-head ViT patch attention (`transformers.ViTConfig` + `ViTModel` strictly offline)
   with empirical proof of positional-embedding permutation equivariance and [CLS]-to-patch maps.
2. Asymmetric self-supervised Masked Autoencoder (`mask_ratio = 0.75`) trained offline on
   unlabelled synthetic RGB industrial texture images with exact masked-patch MSE loss.
3. DINO-style multi-scale patch features + greedy k-Center Coreset `PatchCore` memory bank
   fit on normal-only training samples, producing pixel-level defect heatmaps, image AUROC,
   pixel IoU, and Per-Region Overlap (PRO).
"""

from __future__ import annotations

import argparse
import math
import os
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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import ViTConfig, ViTModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cv2.setNumThreads(1)
torch.set_num_threads(1)


@dataclass(frozen=True)
class ViTMAEPatchCoreConfig:
    """Deterministic configuration for offline ViT + MAE + PatchCore inspection lab."""

    seed: int = 42
    image_size: int = 48
    patch_size: int = 8
    fine_patch_size: int = 4
    n_train_normal: int = 16
    n_test_normal: int = 12
    n_test_defect: int = 12
    mae_mask_ratio: float = 0.75
    mae_steps: int = 28
    mae_lr: float = 5.0e-3
    coreset_ratio: float = 0.12


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch for reproducible CPU execution."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _generate_woven_texture(
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a realistic brushed/woven RGB industrial material tile in [0, 1]."""
    coords = np.linspace(0.0, 2.0 * np.pi, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    freq_x = float(rng.uniform(4.8, 5.2))
    freq_y = float(rng.uniform(4.8, 5.2))
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))
    gain = float(rng.uniform(0.94, 1.06))

    weave = 0.50 + 0.14 * np.sin(freq_x * xx + phase_x) + 0.12 * np.cos(freq_y * yy + phase_y)
    fine = 0.05 * np.sin(10.0 * xx + 10.0 * yy + phase_x)
    illum = 1.0 + 0.06 * np.sin(0.5 * xx + 0.5 * yy)

    base = np.clip((weave + fine) * illum * gain, 0.05, 0.95)
    r = np.clip(base * 0.88 + 0.07, 0.0, 1.0)
    g = np.clip(base * 0.94 + 0.04, 0.0, 1.0)
    b = np.clip(base * 1.02 + 0.02, 0.0, 1.0)
    img = np.stack([r, g, b], axis=-1).astype(np.float32)

    img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.55)
    noise = rng.normal(0.0, 0.012, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def _inject_industrial_defect(
    normal_img: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a localized defect (burn pit, scratch, or chemical stain) with exact pixel mask."""
    h, w, _ = normal_img.shape
    defective = normal_img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    defect_kind = int(rng.integers(0, 3))
    cx = int(rng.integers(10, w - 10))
    cy = int(rng.integers(10, h - 10))

    if defect_kind == 0:
        # Dark circular burn pit with warm scorched rim
        radius = int(rng.integers(5, 8))
        cv2.circle(mask, (cx, cy), radius, 1, thickness=-1)
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner = dist <= radius
        defective[inner, 0] = np.clip(0.88 + rng.normal(0.0, 0.02, size=int(inner.sum())), 0.0, 1.0)
        defective[inner, 1] = np.clip(0.14 + rng.normal(0.0, 0.02, size=int(inner.sum())), 0.0, 1.0)
        defective[inner, 2] = np.clip(0.12 + rng.normal(0.0, 0.02, size=int(inner.sum())), 0.0, 1.0)
    elif defect_kind == 1:
        # High-contrast metallic scratch / crack
        angle = float(rng.uniform(0.0, np.pi))
        length = int(rng.integers(10, 16))
        dx = int(round(math.cos(angle) * length / 2.0))
        dy = int(round(math.sin(angle) * length / 2.0))
        p1 = (max(4, min(w - 5, cx - dx)), max(4, min(h - 5, cy - dy)))
        p2 = (max(4, min(w - 5, cx + dx)), max(4, min(h - 5, cy + dy)))
        cv2.line(mask, p1, p2, 1, thickness=4)
        m_bool = mask > 0
        defective[m_bool] = np.array([0.08, 0.06, 0.92], dtype=np.float32)
    else:
        # Foreign rectangular contaminant patch
        rw = int(rng.integers(7, 11))
        rh = int(rng.integers(7, 11))
        x0 = max(5, min(w - rw - 5, cx - rw // 2))
        y0 = max(5, min(h - rh - 5, cy - rh // 2))
        mask[y0 : y0 + rh, x0 : x0 + rw] = 1
        m_bool = mask > 0
        defective[m_bool] = np.array([0.92, 0.85, 0.10], dtype=np.float32)

    defective = cv2.GaussianBlur(defective, (3, 3), sigmaX=0.4)
    return np.clip(defective, 0.0, 1.0).astype(np.float32), mask


def build_industrial_inspection_dataset(
    cfg: ViTMAEPatchCoreConfig,
) -> dict[str, Any]:
    """Generate normal-only training tiles and normal + defective test tiles with GT masks."""
    rng = np.random.default_rng(cfg.seed)
    train_normal = np.stack(
        [_generate_woven_texture(cfg.image_size, rng) for _ in range(cfg.n_train_normal)],
        axis=0,
    )
    test_normal = np.stack(
        [_generate_woven_texture(cfg.image_size, rng) for _ in range(cfg.n_test_normal)],
        axis=0,
    )
    test_normal_masks = np.zeros(
        (cfg.n_test_normal, cfg.image_size, cfg.image_size), dtype=np.uint8
    )

    defect_imgs: list[np.ndarray] = []
    defect_masks: list[np.ndarray] = []
    for _ in range(cfg.n_test_defect):
        base = _generate_woven_texture(cfg.image_size, rng)
        d_img, d_mask = _inject_industrial_defect(base, rng)
        defect_imgs.append(d_img)
        defect_masks.append(d_mask)

    test_images = np.concatenate([test_normal, np.stack(defect_imgs, axis=0)], axis=0)
    test_masks = np.concatenate([test_normal_masks, np.stack(defect_masks, axis=0)], axis=0)
    test_labels = np.array(
        [0] * cfg.n_test_normal + [1] * cfg.n_test_defect, dtype=np.int64
    )
    return {
        "train_normal": train_normal,  # [N_tr, H, W, 3]
        "test_images": test_images,  # [N_te, H, W, 3]
        "test_masks": test_masks,  # [N_te, H, W]
        "test_labels": test_labels,  # [N_te]
    }


def hwcs_to_nchw(images: np.ndarray) -> torch.Tensor:
    """Convert [N, H, W, C] float32 numpy array to [N, C, H, W] torch tensor."""
    return torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float()


def inspect_offline_vit_attention_and_equivariance(
    sample_img: np.ndarray,
    cfg: ViTMAEPatchCoreConfig,
) -> dict[str, Any]:
    """Run offline HF ViTModel, prove pos-embed permutation equivariance, and extract [CLS] attention."""
    set_deterministic_seed(cfg.seed + 10)
    vit_cfg = ViTConfig(
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        num_channels=3,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        attn_implementation="eager",
    )
    model = ViTModel(vit_cfg).eval()
    grid_side = cfg.image_size // cfg.patch_size
    num_patches = grid_side * grid_side

    x = hwcs_to_nchw(sample_img[None, ...])
    with torch.no_grad():
        out = model(pixel_values=x, output_attentions=True)

    # Multi-head attention tensor: [1, num_heads, 1 + num_patches, 1 + num_patches]
    last_attn = out.attentions[-1][0]  # [4, 37, 37]
    cls_to_patches = last_attn[:, 0, 1:].mean(dim=0).numpy().reshape(grid_side, grid_side)
    attn_upsampled = cv2.resize(
        cls_to_patches.astype(np.float32),
        (cfg.image_size, cfg.image_size),
        interpolation=cv2.INTER_CUBIC,
    )
    attn_upsampled = (attn_upsampled - attn_upsampled.min()) / (
        float(attn_upsampled.max() - attn_upsampled.min()) + 1e-8
    )

    # Permutation equivariance proof on patch tokens with vs. without position embeddings
    perm = torch.tensor(np.random.default_rng(cfg.seed).permutation(num_patches), dtype=torch.long)

    def _run_encoder_with_perm(
        zero_pos: bool,
        apply_perm: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            patches = model.embeddings.patch_embeddings(x)  # [1, N, D]
            if apply_perm:
                patches = patches[:, perm, :]
            cls_tok = model.embeddings.cls_token.expand(1, -1, -1)
            tokens = torch.cat([cls_tok, patches], dim=1)
            if not zero_pos:
                tokens = tokens + model.embeddings.position_embeddings
            encoded = model.encoder(tokens).last_hidden_state
            return model.layernorm(encoded)[:, 1:, :]  # patch tokens only

    out_with_pos = _run_encoder_with_perm(zero_pos=False, apply_perm=False)
    out_with_pos_perm = _run_encoder_with_perm(zero_pos=False, apply_perm=True)
    # Compare permuted-input output against permuting the unpermuted output
    diff_with_pos = float((out_with_pos_perm - out_with_pos[:, perm, :]).abs().max().item())

    out_no_pos = _run_encoder_with_perm(zero_pos=True, apply_perm=False)
    out_no_pos_perm = _run_encoder_with_perm(zero_pos=True, apply_perm=True)
    diff_without_pos = float((out_no_pos_perm - out_no_pos[:, perm, :]).abs().max().item())

    # Attention entropy across heads (nats)
    probs = last_attn[:, 0, 1:].clamp_min(1e-9)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    mean_head_entropy = float((-(probs * probs.log()).sum(dim=-1)).mean().item())

    return {
        "num_patches": num_patches,
        "num_heads": vit_cfg.num_attention_heads,
        "hidden_size": vit_cfg.hidden_size,
        "attention_shape": list(out.attentions[-1].shape),
        "permutation_diff_without_pos": diff_without_pos,
        "permutation_diff_with_pos": diff_with_pos,
        "cls_attention_map_48x48": attn_upsampled,
        "mean_head_entropy": mean_head_entropy,
        "vit_model": model,
    }


def build_2d_sincos_pos_embed(grid_side: int, dim: int) -> torch.Tensor:
    """Construct fixed 2D sinusoidal positional embeddings [1, grid_side^2, dim]."""
    assert dim % 4 == 0, "Positional embedding dimension must be divisible by 4."
    half_dim = dim // 2
    omega = torch.arange(half_dim // 2, dtype=torch.float32) / (half_dim / 2.0)
    omega = 1.0 / (10000.0**omega)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_side, dtype=torch.float32),
        torch.arange(grid_side, dtype=torch.float32),
        indexing="ij",
    )
    out_y = torch.outer(grid_y.reshape(-1), omega)
    out_x = torch.outer(grid_x.reshape(-1), omega)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos.unsqueeze(0)


class AsymmetricMaskedAutoencoderViT(nn.Module):
    """Asymmetric ViT Masked Autoencoder: heavy encoder on visible tokens, light decoder on all tokens."""

    def __init__(
        self,
        image_size: int = 48,
        patch_size: int = 8,
        in_channels: int = 3,
        enc_dim: int = 64,
        enc_depth: int = 2,
        enc_heads: int = 4,
        dec_dim: int = 32,
        dec_depth: int = 1,
        dec_heads: int = 4,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid_side = image_size // patch_size
        self.num_patches = self.grid_side * self.grid_side
        self.patch_dim = patch_size * patch_size * in_channels

        self.patch_embed = nn.Linear(self.patch_dim, enc_dim)
        self.register_buffer("enc_pos_embed", build_2d_sincos_pos_embed(self.grid_side, enc_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=enc_heads,
            dim_feedforward=enc_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_depth, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(enc_dim)

        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer("dec_pos_embed", build_2d_sincos_pos_embed(self.grid_side, dec_dim))

        dec_layer = nn.TransformerEncoderLayer(
            d_model=dec_dim,
            nhead=dec_heads,
            dim_feedforward=dec_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_depth, enable_nested_tensor=False)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.pred_head = nn.Linear(dec_dim, self.patch_dim)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, H, W] images into [B, N, P*P*C] patch sequences."""
        b, c, h, w = imgs.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        x = imgs.reshape(b, c, gh, p, gw, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(b, gh * gw, p * p * c)
        return x

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """Convert [B, N, P*P*C] patch sequences back into [B, C, H, W] images."""
        b = patches.shape[0]
        p = self.patch_size
        g = self.grid_side
        x = patches.reshape(b, g, g, p, p, self.in_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, self.in_channels, g * p, g * p)
        return x

    def random_masking(
        self,
        tokens: torch.Tensor,
        mask_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Randomly mask `mask_ratio` of patch tokens; return visible tokens, binary mask, ids_restore."""
        b, n, d = tokens.shape
        len_keep = max(1, int(round(n * (1.0 - mask_ratio))))
        noise = torch.rand(b, n, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_visible = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

        # Binary mask: 0 = kept (visible), 1 = masked (to reconstruct)
        mask = torch.ones((b, n), device=tokens.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_visible, mask, ids_restore

    def encode_all_patches(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract both shallow patch embeddings and deep encoder patch tokens (no masking)."""
        patches = self.patchify(imgs)
        shallow = self.patch_embed(patches)
        tokens = shallow + self.enc_pos_embed
        deep = self.enc_norm(self.encoder(tokens))
        return shallow, deep

    def forward(
        self,
        imgs: torch.Tensor,
        mask_ratio: float = 0.75,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute masked-patch MSE loss, reconstructed patches, and binary mask [B, N]."""
        target = self.patchify(imgs)
        tokens = self.patch_embed(target) + self.enc_pos_embed
        x_vis, mask, ids_restore = self.random_masking(tokens, mask_ratio=mask_ratio)

        # Asymmetric encoder sees only visible tokens (25% when mask_ratio=0.75)
        latent = self.enc_norm(self.encoder(x_vis))
        dec_vis = self.enc_to_dec(latent)

        # Append shared learnable [MASK] tokens and unshuffle back to 2D spatial order
        num_masked = target.shape[1] - dec_vis.shape[1]
        mask_tokens = self.mask_token.expand(imgs.shape[0], num_masked, -1)
        dec_full = torch.cat([dec_vis, mask_tokens], dim=1)
        dec_full = torch.gather(
            dec_full,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, dec_full.shape[-1]),
        )
        dec_full = dec_full + self.dec_pos_embed
        pred = self.pred_head(self.dec_norm(self.decoder(dec_full)))

        # Exact MAE loss: mean squared error strictly over masked patches M
        per_patch_mse = ((pred - target) ** 2).mean(dim=-1)  # [B, N]
        loss = (per_patch_mse * mask).sum() / mask.sum().clamp_min(1.0)
        return loss, pred, mask


def train_offline_mae(
    train_normal: np.ndarray,
    cfg: ViTMAEPatchCoreConfig,
) -> dict[str, Any]:
    """Self-supervised MAE training on unlabelled normal images with 75% patch masking."""
    set_deterministic_seed(cfg.seed + 20)
    x_train = hwcs_to_nchw(train_normal)
    model = AsymmetricMaskedAutoencoderViT(
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.mae_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.mae_steps)

    loss_history: list[float] = []
    model.train()
    for _ in range(cfg.mae_steps):
        optimizer.zero_grad()
        loss, _, _ = model(x_train, mask_ratio=cfg.mae_mask_ratio)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.item()))

    # Deterministic visual reconstruction on sample 0
    set_deterministic_seed(cfg.seed + 21)
    model.eval()
    with torch.no_grad():
        sample_t = x_train[:1]
        _, pred_patches, mask = model(sample_t, mask_ratio=cfg.mae_mask_ratio)
        orig_patches = model.patchify(sample_t)
        mask_3d = mask.unsqueeze(-1)
        masked_patches = orig_patches * (1.0 - mask_3d) + 0.15 * mask_3d
        recon_patches = orig_patches * (1.0 - mask_3d) + pred_patches.clamp(0.0, 1.0) * mask_3d

        masked_img = model.unpatchify(masked_patches)[0].permute(1, 2, 0).numpy()
        recon_img = model.unpatchify(recon_patches)[0].permute(1, 2, 0).numpy()

    return {
        "model": model,
        "mask_ratio": cfg.mae_mask_ratio,
        "initial_masked_mse": loss_history[0],
        "final_masked_mse": loss_history[-1],
        "mse_reduction_ratio": 1.0 - (loss_history[-1] / max(loss_history[0], 1e-8)),
        "loss_history": loss_history,
        "sample_original": train_normal[0],
        "sample_masked": np.clip(masked_img, 0.0, 1.0),
        "sample_reconstructed": np.clip(recon_img, 0.0, 1.0),
        "visible_patch_count": int((mask[0] == 0).sum().item()),
        "masked_patch_count": int((mask[0] == 1).sum().item()),
    }


def extract_multiscale_patch_features(
    mae_model: AsymmetricMaskedAutoencoderViT,
    images: np.ndarray,
    fine_patch_size: int = 4,
) -> tuple[np.ndarray, int]:
    """Extract DINO/PatchCore-style multi-scale patch descriptors [N, G_f*G_f, D] on fine grid."""
    x = hwcs_to_nchw(images)
    n_imgs, c_ch, h, w = x.shape
    g_coarse = mae_model.grid_side
    g_fine = h // fine_patch_size
    mae_model.eval()
    with torch.no_grad():
        shallow, deep = mae_model.encode_all_patches(x)
        # Coarse ViT/MAE encoder tokens [N, D_tot, G_c, G_c] upsampled to fine grid G_f x G_f
        coarse_grid = torch.cat([shallow, deep], dim=-1).transpose(1, 2).reshape(n_imgs, -1, g_coarse, g_coarse)
        up_grid = F.interpolate(coarse_grid, size=(g_fine, g_fine), mode="bilinear", align_corners=False)
        # PatchCore locally aware neighborhood aggregation (sharp center + 3x3 context)
        local_grid = 0.75 * up_grid + 0.25 * F.avg_pool2d(up_grid, kernel_size=3, stride=1, padding=1)

        # Fine-scale 4x4 RGB patch descriptors for crisp pixel-level industrial localization
        p_fine = x.reshape(n_imgs, c_ch, g_fine, fine_patch_size, g_fine, fine_patch_size)
        p_fine = p_fine.permute(0, 2, 4, 3, 5, 1).reshape(n_imgs, g_fine * g_fine, fine_patch_size * fine_patch_size, c_ch)
        p_mean = p_fine.mean(dim=2)
        p_std = p_fine.std(dim=2)
        p_range = p_fine.amax(dim=2) - p_fine.amin(dim=2)
        fine_tokens = torch.cat([p_mean, p_std, p_range], dim=-1)  # [N, G_f^2, 9]

        neural_tokens = F.normalize(local_grid.flatten(2).transpose(1, 2), p=2, dim=-1) * 0.28
        fused = torch.cat([neural_tokens, fine_tokens * 2.5], dim=-1)
        return fused.numpy().astype(np.float32), g_fine


def greedy_kcenter_coreset(
    features: np.ndarray,
    coreset_ratio: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy k-Center Coreset subsampling minimizing worst-case distance to memory bank."""
    n_total = features.shape[0]
    target_k = max(12, min(n_total, int(round(n_total * coreset_ratio))))
    rng = np.random.default_rng(seed)

    first_idx = int(rng.integers(0, n_total))
    selected_indices: list[int] = [first_idx]
    min_dists = cdist(features, features[first_idx : first_idx + 1], metric="euclidean").reshape(-1)

    for _ in range(1, target_k):
        next_idx = int(np.argmax(min_dists))
        selected_indices.append(next_idx)
        diff = features - features[next_idx]
        new_dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        min_dists = np.minimum(min_dists, new_dists)

    idx_arr = np.asarray(selected_indices, dtype=np.int64)
    return features[idx_arr], idx_arr


def compute_pro_and_iou(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Compute pixel-level IoU and Per-Region Overlap (PRO) over defective images."""
    pred_masks = (anomaly_maps >= threshold).astype(np.uint8)
    inter = float(np.logical_and(pred_masks > 0, gt_masks > 0).sum())
    union = float(np.logical_or(pred_masks > 0, gt_masks > 0).sum())
    pixel_iou = inter / max(union, 1.0)

    region_overlaps: list[float] = []
    for pred_m, gt_m in zip(pred_masks, gt_masks, strict=True):
        if int(gt_m.sum()) == 0:
            continue
        num_labels, comp_map = cv2.connectedComponents(gt_m.astype(np.uint8))
        for cid in range(1, num_labels):
            comp = comp_map == cid
            overlap = float(np.logical_and(pred_m > 0, comp).sum()) / max(float(comp.sum()), 1.0)
            region_overlaps.append(overlap)

    pro_score = float(np.mean(region_overlaps)) if region_overlaps else 0.0
    return pixel_iou, pro_score


def run_patchcore_anomaly_detection(
    mae_model: AsymmetricMaskedAutoencoderViT,
    dataset: dict[str, Any],
    cfg: ViTMAEPatchCoreConfig,
) -> dict[str, Any]:
    """Fit PatchCore coreset on normal-only train patches and evaluate image AUROC & pixel IoU/PRO."""
    train_feats, grid_side = extract_multiscale_patch_features(
        mae_model, dataset["train_normal"], fine_patch_size=cfg.fine_patch_size
    )
    test_feats, _ = extract_multiscale_patch_features(
        mae_model, dataset["test_images"], fine_patch_size=cfg.fine_patch_size
    )

    n_train, n_patches, dim = train_feats.shape
    memory_full = train_feats.reshape(n_train * n_patches, dim)
    coreset_bank, coreset_indices = greedy_kcenter_coreset(
        memory_full,
        coreset_ratio=cfg.coreset_ratio,
        seed=cfg.seed + 30,
    )

    h = w = cfg.image_size

    # Calibrate normal pixel-score distribution strictly from normal-only training tiles
    train_scores_all: list[np.ndarray] = []
    for idx in range(n_train):
        dmat = cdist(train_feats[idx], coreset_bank, metric="euclidean")
        p_scores = dmat.min(axis=1).reshape(grid_side, grid_side).astype(np.float32)
        up = cv2.resize(p_scores, (w, h), interpolation=cv2.INTER_LINEAR)
        train_scores_all.append(up)
    normal_cal_maps = np.stack(train_scores_all, axis=0)

    test_maps: list[np.ndarray] = []
    image_scores: list[float] = []
    for idx in range(test_feats.shape[0]):
        dmat = cdist(test_feats[idx], coreset_bank, metric="euclidean")
        p_scores = dmat.min(axis=1).astype(np.float32)
        image_scores.append(float(p_scores.max()))
        up = cv2.resize(
            p_scores.reshape(grid_side, grid_side),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        test_maps.append(up)

    test_maps_arr = np.stack(test_maps, axis=0)
    image_scores_arr = np.asarray(image_scores, dtype=np.float32)
    test_labels = dataset["test_labels"]
    test_masks = dataset["test_masks"]

    image_auroc = float(roc_auc_score(test_labels, image_scores_arr))
    fpr, tpr, _ = roc_curve(test_labels, image_scores_arr)
    pixel_auroc = float(roc_auc_score(test_masks.reshape(-1), test_maps_arr.reshape(-1)))

    # Threshold calibrated strictly from normal-only upper tail (zero defective leakage!)
    normal_p999 = float(np.quantile(normal_cal_maps, 0.999))
    defect_maps = test_maps_arr[test_labels == 1]
    defect_masks = test_masks[test_labels == 1]
    pixel_threshold = float(normal_p999 * 5.0)
    pixel_iou, pixel_pro = compute_pro_and_iou(defect_maps, defect_masks, threshold=pixel_threshold)

    # Pick a high-contrast defective example for visualization
    first_defect_idx = int(np.where(test_labels == 1)[0][0])

    return {
        "full_bank_size": int(memory_full.shape[0]),
        "coreset_bank_size": int(coreset_bank.shape[0]),
        "coreset_compression_ratio": float(coreset_bank.shape[0] / memory_full.shape[0]),
        "coreset_indices": coreset_indices,
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "pixel_iou": pixel_iou,
        "pixel_pro": pixel_pro,
        "pixel_threshold": pixel_threshold,
        "normal_score_mean": float(image_scores_arr[test_labels == 0].mean()),
        "defect_score_mean": float(image_scores_arr[test_labels == 1].mean()),
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "demo_defect_image": dataset["test_images"][first_defect_idx],
        "demo_defect_mask": test_masks[first_defect_idx],
        "demo_anomaly_map": test_maps_arr[first_defect_idx],
    }


def run_vit_mae_patchcore_lab(
    config: ViTMAEPatchCoreConfig | None = None,
) -> dict[str, Any]:
    """Run the full offline ViT + Self-Supervised MAE + PatchCore Anomaly Detection pipeline."""
    cfg = config or ViTMAEPatchCoreConfig()
    dataset = build_industrial_inspection_dataset(cfg)
    first_defect_idx = int(np.where(dataset["test_labels"] == 1)[0][0])

    vit_report = inspect_offline_vit_attention_and_equivariance(
        dataset["test_images"][first_defect_idx],
        cfg,
    )
    mae_report = train_offline_mae(dataset["train_normal"], cfg)
    patchcore_report = run_patchcore_anomaly_detection(
        mae_report["model"],
        dataset,
        cfg,
    )
    return {
        "config": cfg,
        "vit": vit_report,
        "mae": mae_report,
        "patchcore": patchcore_report,
    }


def plot_vit_mae_patchcore_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render a 3-panel diagnostic grid: MAE reconstruction, ViT CLS attention, PatchCore + ROC."""
    mae = report["mae"]
    vit = report["vit"]
    pc = report["patchcore"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=120)

    # Panel 1: Side-by-side MAE strip (Original | 75% Masked | Reconstructed)
    strip = np.concatenate(
        [mae["sample_original"], mae["sample_masked"], mae["sample_reconstructed"]],
        axis=1,
    )
    axes[0].imshow(np.clip(strip, 0.0, 1.0))
    axes[0].axvline(x=48 - 0.5, color="white", linestyle="--", linewidth=1.2)
    axes[0].axvline(x=96 - 0.5, color="white", linestyle="--", linewidth=1.2)
    axes[0].set_title(
        f"MAE 75% Masking (Orig | Masked | Recon)\n"
        f"MSE: {mae['initial_masked_mse']:.4f} -> {mae['final_masked_mse']:.4f}",
        fontsize=9.5,
    )
    axes[0].set_xticks([24, 72, 120])
    axes[0].set_xticklabels(["Original", "75% Masked", "Reconstructed"], fontsize=8.5)
    axes[0].set_yticks([])

    # Panel 2: Offline ViT [CLS]-to-Patch Attention Overlay
    axes[1].imshow(np.clip(pc["demo_defect_image"], 0.0, 1.0))
    axes[1].imshow(vit["cls_attention_map_48x48"], cmap="magma", alpha=0.52)
    axes[1].set_title(
        f"Offline ViT [CLS] Attention ({vit['num_heads']} heads)\n"
        f"PermDiff noPos={vit['permutation_diff_without_pos']:.1e} | withPos={vit['permutation_diff_with_pos']:.2f}",
        fontsize=9.5,
    )
    axes[1].axis("off")

    # Panel 3: PatchCore Defect Heatmap Overlay + Inset ROC Curve
    amap = pc["demo_anomaly_map"]
    amap_norm = (amap - amap.min()) / (float(amap.max() - amap.min()) + 1e-8)
    axes[2].imshow(np.clip(pc["demo_defect_image"], 0.0, 1.0))
    axes[2].imshow(amap_norm, cmap="jet", alpha=0.48)
    axes[2].contour(pc["demo_defect_mask"], levels=[0.5], colors=["lime"], linewidths=1.6)
    axes[2].set_title(
        f"PatchCore Coreset ({pc['coreset_bank_size']}/{pc['full_bank_size']})\n"
        f"Img AUROC={pc['image_auroc']:.3f} | IoU={pc['pixel_iou']:.2f} | PRO={pc['pixel_pro']:.2f}",
        fontsize=9.5,
    )
    axes[2].axis("off")

    # Inset ROC curve inside Panel 3 bottom-right
    inset = axes[2].inset_axes([0.55, 0.05, 0.42, 0.38])
    inset.plot(pc["roc_fpr"], pc["roc_tpr"], color="#00d4ff", linewidth=2.0)
    inset.plot([0, 1], [0, 1], color="white", linestyle=":", linewidth=1.0)
    inset.set_facecolor("#111827")
    inset.set_xlim(-0.02, 1.02)
    inset.set_ylim(-0.02, 1.05)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title(f"ROC {pc['image_auroc']:.2f}", color="white", fontsize=7.5, pad=2)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=120, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 11 offline ViT, MAE, and PatchCore lab."""
    parser = argparse.ArgumentParser(
        description="Offline Vision Transformer (ViT), Self-Supervised MAE & PatchCore Anomaly Lab."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--steps", type=int, default=28, help="MAE self-supervised training steps.")
    parser.add_argument("--fast", action="store_true", help="Fast smoke mode for quick CLI rendering.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path.")
    args = parser.parse_args(argv)

    cfg = ViTMAEPatchCoreConfig(
        seed=args.seed,
        mae_steps=10 if args.fast else args.steps,
        n_train_normal=8 if args.fast else 16,
        n_test_normal=6 if args.fast else 12,
        n_test_defect=6 if args.fast else 12,
    )
    report = run_vit_mae_patchcore_lab(cfg)

    vit = report["vit"]
    mae = report["mae"]
    pc = report["patchcore"]

    print(
        f"[ViT] shape={vit['attention_shape']} | "
        f"perm_diff(no_pos)={vit['permutation_diff_without_pos']:.2e} | "
        f"perm_diff(with_pos)={vit['permutation_diff_with_pos']:.3f}"
    )
    print(
        f"[MAE] mask_ratio={mae['mask_ratio']:.2f} "
        f"(vis={mae['visible_patch_count']}, masked={mae['masked_patch_count']}) | "
        f"MSE {mae['initial_masked_mse']:.4f} -> {mae['final_masked_mse']:.4f} "
        f"(-{mae['mse_reduction_ratio'] * 100:.1f}%)"
    )
    print(
        f"[PatchCore] coreset={pc['coreset_bank_size']}/{pc['full_bank_size']} | "
        f"image_AUROC={pc['image_auroc']:.3f} | pixel_AUROC={pc['pixel_auroc']:.3f} | "
        f"pixel_IoU={pc['pixel_iou']:.3f} | PRO={pc['pixel_pro']:.3f}"
    )

    if args.out is not None:
        fig = plot_vit_mae_patchcore_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
