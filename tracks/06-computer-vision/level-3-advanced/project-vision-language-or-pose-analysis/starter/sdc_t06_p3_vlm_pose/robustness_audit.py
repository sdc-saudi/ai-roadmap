"""Pillar 3: Offline ViT PatchCore anomaly detection (AUROC), visual drift monitor (Laplacian/PSI/Wasserstein),
physical adversarial patch PGD & subgroup disparity audit, and SafeTensors SHA-256 reload parity.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.stats import wasserstein_distance
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from transformers import ViTConfig, ViTModel

from sdc_t06_p3_vlm_pose.schemas import RobustnessMetrics, SafeTensorsAudit

cv2.setNumThreads(1)
torch.set_num_threads(1)


def _make_surface_patchcore_images(n: int, defect: bool, seed: int) -> np.ndarray:
    """Synthesize 48x48 periodic industrial surfaces (normal vs localized dark scratch defect)."""
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, 48, 48, 3), dtype=np.uint8)
    y_grid, x_grid = np.meshgrid(np.arange(48), np.arange(48), indexing="ij")
    pattern = 135.0 + 28.0 * np.sin(2.0 * np.pi * x_grid / 12.0) + 18.0 * np.cos(2.0 * np.pi * y_grid / 12.0)
    for i in range(n):
        im = np.stack([pattern, pattern * 0.98, pattern * 0.95], axis=-1) + rng.normal(0.0, 3.0, size=(48, 48, 3))
        im_u8 = np.clip(im, 0, 255).astype(np.uint8)
        if defect:
            dx = int(rng.integers(10, 30))
            dy = int(rng.integers(10, 30))
            cv2.rectangle(im_u8, (dx, dy), (dx + 9, dy + 9), (240, 35, 35), thickness=-1)
        imgs[i] = im_u8
    return imgs


@functools.lru_cache(maxsize=8)
def _cached_vit(seed: int, fast: bool) -> ViTModel:
    torch.manual_seed(seed)
    vit_cfg = ViTConfig(
        image_size=24 if fast else 48,
        patch_size=8,
        num_channels=3,
        hidden_size=16 if fast else 32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=32 if fast else 64,
    )
    return ViTModel(vit_cfg).eval()


def _run_vit_patchcore_auroc(seed: int, fast: bool = False) -> float:
    """Run offline HF ViTModel patch embeddings + PatchCore kNN memory bank (normal-only training)."""
    vit = _cached_vit(seed, fast)

    n_tr = 2 if fast else 3
    n_te = 2 if fast else 3
    normal_tr = _make_surface_patchcore_images(n_tr, defect=False, seed=seed + 1)
    normal_te = _make_surface_patchcore_images(n_te, defect=False, seed=seed + 2)
    defect_te = _make_surface_patchcore_images(n_te, defect=True, seed=seed + 3)

    def _patch_feats(imgs_u8: np.ndarray) -> np.ndarray:
        if fast:
            imgs_u8 = np.stack([cv2.resize(im, (24, 24)) for im in imgs_u8], axis=0)
        t = torch.from_numpy(imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
        with torch.no_grad():
            seq = vit(pixel_values=t).last_hidden_state[:, 1:, :].numpy()  # drop [CLS]
        return seq

    feat_dim = 16 if fast else 32
    tr_bank = _patch_feats(normal_tr).reshape(-1, feat_dim)
    # Compact greedy k-center coreset (20%)
    rng = np.random.default_rng(seed)
    k_target = max(16, int(len(tr_bank) * 0.20))
    chosen = [int(rng.integers(0, len(tr_bank)))]
    min_d = np.linalg.norm(tr_bank - tr_bank[chosen[0]], axis=1)
    for _ in range(k_target - 1):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, np.linalg.norm(tr_bank - tr_bank[nxt], axis=1))
    coreset = tr_bank[chosen]

    eval_imgs = np.concatenate([normal_te, defect_te], axis=0)
    eval_y = np.array([0] * len(normal_te) + [1] * len(defect_te))
    eval_feats = _patch_feats(eval_imgs)  # (16, 36, 32)
    scores = []
    for pf in eval_feats:
        dists = np.linalg.norm(pf[:, None, :] - coreset[None, :, :], axis=-1)
        scores.append(float(dists.min(axis=1).max()))
    return float(roc_auc_score(eval_y, scores))


def _draw_struct_img(cls_id: int, rng: np.random.Generator) -> np.ndarray:
    bg = rng.integers(32, 54, size=3, dtype=np.int32)
    fg = tuple(int(c) for c in rng.integers(190, 232, size=3))
    img = np.broadcast_to(bg.astype(np.uint8), (48, 48, 3)).copy()
    cx = int(24 + rng.integers(-3, 4))
    cy = int(24 + rng.integers(-3, 4))
    if cls_id == 0:
        for y in range(6, 42, 8):
            cv2.rectangle(img, (6, y), (41, y + 3), fg, -1)
    elif cls_id == 1:
        for x in range(6, 42, 8):
            cv2.rectangle(img, (x, 6), (x + 3, 41), fg, -1)
    elif cls_id == 2:
        cv2.circle(img, (cx, cy), 16, fg, 3)
        cv2.circle(img, (cx, cy), 8, fg, 3)
        cv2.circle(img, (cx, cy), 3, fg, -1)
    else:
        cv2.line(img, (7, 7), (40, 40), fg, 4)
        cv2.line(img, (40, 7), (7, 40), fg, 4)
        cv2.rectangle(img, (cx - 5, cy - 5), (cx + 5, cy + 5), fg, 2)
    return np.clip(img.astype(np.float32) + rng.normal(0.0, 4.0, size=img.shape), 0, 255).astype(np.uint8)


def _degrade(imgs: np.ndarray, mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        f = im.astype(np.float32)
        if mode == "clean":
            d = f
        elif mode == "defocus":
            d = cv2.GaussianBlur(f, (7, 7), sigmaX=2.2)
        elif mode == "low_light":
            d = np.clip(f * 0.16 - 10.0, 0.0, 255.0) + rng.normal(0.0, 14.0, size=f.shape)
        elif mode == "low_contrast":
            d = 126.0 + (f - 126.0) * 0.14 + rng.normal(0.0, 13.0, size=f.shape)
        elif mode == "sensor_noise":
            d = f + rng.normal(0.0, 34.0, size=f.shape)
        else:
            d = f.copy()
            ox, oy = int(rng.integers(2, 30)), int(rng.integers(2, 30))
            d[oy : oy + 16, ox : ox + 16] = 85.0
        out[i] = np.clip(d, 0, 255).astype(np.uint8)
    return out


def _to_tensor(imgs: np.ndarray, per_image_norm: bool) -> torch.Tensor:
    x = imgs.astype(np.float32) / 255.0
    if per_image_norm:
        m = x.mean(axis=(1, 2), keepdims=True)
        s = x.std(axis=(1, 2), keepdims=True) + 1e-4
        x = np.clip((x - m) / s, -3.0, 3.0) * 0.25 + 0.5
    return torch.from_numpy(x.transpose(0, 3, 1, 2)).float()


class _RobustGroupNormCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(16 * 9, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _psi_16(ref_luma: np.ndarray, cur_luma: np.ndarray) -> float:
    edges = np.linspace(0.0, 255.0, 9)
    p, _ = np.histogram(ref_luma, bins=edges)
    q, _ = np.histogram(cur_luma, bins=edges)
    pp = (p + 1.0) / float(p.sum() + 8)
    qp = (q + 1.0) / float(q.sum() + 8)
    return float(np.sum((qp - pp) * np.log(qp / pp)))


def evaluate_robustness_pillar(
    *,
    epochs: int = 16,
    pgd_steps: int = 12,
    seed: int = 42,
) -> RobustnessMetrics:
    """Evaluate PatchCore AUROC, visual drift alerts, PGD physical patch, and subgroup disparity."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    is_fast = epochs <= 2
    patchcore_auroc = _run_vit_patchcore_auroc(seed=seed, fast=is_fast)

    rng_tr = np.random.default_rng(seed + 11)
    rng_ev = np.random.default_rng(seed + 22)
    n_tr_cls = 1 if is_fast else 4
    n_ev_cls = 1 if is_fast else 4
    x_tr = np.stack([_draw_struct_img(c, rng_tr) for c in range(4) for _ in range(n_tr_cls)], axis=0)
    y_tr = np.array([c for c in range(4) for _ in range(n_tr_cls)], dtype=np.int64)
    x_ev = np.stack([_draw_struct_img(c, rng_ev) for c in range(4) for _ in range(n_ev_cls)], axis=0)
    y_ev = np.array([c for c in range(4) for _ in range(n_ev_cls)], dtype=np.int64)

    # Visual drift check: Laplacian blur + illumination PSI + HSV Wasserstein
    ref_lap = float(np.mean([cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for i in x_tr[:24]]))
    ref_luma = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).ravel() for i in x_tr[:24]]).astype(np.float32)
    ref_v = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2HSV)[:, :, 2].ravel() for i in x_tr[:24]]).astype(np.float32)

    ev_lap = float(np.mean([cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for i in x_ev]))
    ev_luma = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).ravel() for i in x_ev]).astype(np.float32)
    clean_alert = bool((ev_lap / max(ref_lap, 1e-6) < 0.45) or (_psi_16(ref_luma, ev_luma) > 0.20))

    defoc = _degrade(x_ev, "defocus", seed=seed + 31)
    defoc_lap = float(np.mean([cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for i in defoc]))
    defocus_alert = bool(defoc_lap / max(ref_lap, 1e-6) < 0.45)

    low_lt = _degrade(x_ev, "low_light", seed=seed + 32)
    low_luma = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).ravel() for i in low_lt]).astype(np.float32)
    low_v = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2HSV)[:, :, 2].ravel() for i in low_lt]).astype(np.float32)
    low_psi = _psi_16(ref_luma, low_luma)
    low_w = float(wasserstein_distance(ref_v / 255.0, low_v / 255.0))

    # Train Standard vs Hardened GroupNorm CNN
    def _fit(hardened: bool, s: int) -> _RobustGroupNormCNN:
        torch.manual_seed(s)
        m = _RobustGroupNormCNN()
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-2, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        if hardened:
            views = (
                [
                    _to_tensor(x_tr, True),
                    _to_tensor(_degrade(x_tr, "low_light", s + 1), True),
                ]
                if is_fast
                else [
                    _to_tensor(x_tr, True),
                    _to_tensor(_degrade(x_tr, "low_light", s + 1), True),
                    _to_tensor(_degrade(x_tr, "low_contrast", s + 2), True),
                    _to_tensor(_degrade(x_tr, "sensor_noise", s + 3), True),
                    _to_tensor(_degrade(x_tr, "occlusion", s + 4), True),
                ]
            )
            xa = torch.cat(views, dim=0)
            ya = torch.from_numpy(y_tr).long().repeat(len(views))
        else:
            xa = _to_tensor(x_tr, False)
            ya = torch.from_numpy(y_tr).long()
        rng_b = np.random.default_rng(s + 9)
        for ep in range(epochs):
            perm = torch.from_numpy(rng_b.permutation(len(ya)))
            for st in range(0, len(ya), 48):
                idx = perm[st : st + 48]
                xb = xa[idx].clone()
                yb = ya[idx]
                if hardened and ep >= 2:
                    half = len(xb) // 2
                    py, px = int(rng_b.integers(0, 36)), int(rng_b.integers(0, 36))
                    xb[:half, :, py : py + 12, px : px + 12] = torch.from_numpy(
                        rng_b.uniform(0.0, 1.0, size=(half, 3, 12, 12)).astype(np.float32)
                    )
                opt.zero_grad()
                F.cross_entropy(m(xb), yb).backward()
                opt.step()
            sched.step()
        return m.eval()

    std_m = _fit(False, seed + 41)
    hard_m = _fit(True, seed + 42)

    with torch.no_grad():
        std_clean_acc = float(accuracy_score(y_ev, std_m(_to_tensor(x_ev, False)).argmax(1).numpy()))

    # Physical 12x12 PGD adversarial patch against Standard CNN
    xc = _to_tensor(x_ev, False)
    yt = torch.from_numpy(y_ev).long()
    patch = torch.full((xc.shape[0], 3, 12, 12), 0.5, requires_grad=True)
    for _ in range(pgd_steps):
        xp = xc.clone()
        xp[:, :, 18:30, 18:30] = patch
        loss = F.cross_entropy(std_m(xp), yt)
        g = torch.autograd.grad(loss, patch)[0]
        with torch.no_grad():
            patch.add_(0.22 * g.sign()).clamp_(0.0, 1.0)
        patch.requires_grad_(True)

    with torch.no_grad():
        xp = xc.clone()
        xp[:, :, 18:30, 18:30] = patch.detach()
        patched_u8 = np.clip(xp.numpy().transpose(0, 2, 3, 1) * 255.0, 0, 255).astype(np.uint8)
        std_patched_acc = float(accuracy_score(y_ev, std_m(xp).argmax(1).numpy()))

        # Median + JPEG squeeze defense fed to hardened model
        squeezed = np.empty_like(patched_u8)
        for i, im in enumerate(patched_u8):
            med = cv2.medianBlur(im, 3)
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(med, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
            squeezed[i] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok else med
        defended_acc = float(accuracy_score(y_ev, hard_m(_to_tensor(squeezed, True)).argmax(1).numpy()))

    # Subgroup accuracy & FPR disparity audit
    cohorts = ("clean", "low_light") if is_fast else ("clean", "low_light", "low_contrast", "sensor_noise", "occlusion")
    std_accs, hard_accs, hard_fprs = [], [], []
    for k_idx, c_mode in enumerate(cohorts):
        c_imgs = _degrade(x_ev, c_mode, seed=seed + 70 + k_idx)
        with torch.no_grad():
            ps = std_m(_to_tensor(c_imgs, False)).argmax(1).numpy()
            ph = hard_m(_to_tensor(c_imgs, True)).argmax(1).numpy()
        std_accs.append(float(accuracy_score(y_ev, ps)))
        hard_accs.append(float(accuracy_score(y_ev, ph)))
        cm = confusion_matrix(y_ev, ph, labels=[0, 1, 2, 3])
        tot = int(cm.sum())
        fprs = [int(cm[:, c].sum() - cm[c, c]) / max(tot - int(cm[c, :].sum()), 1) for c in range(4)]
        hard_fprs.append(float(np.mean(fprs)))

    return RobustnessMetrics(
        patchcore_image_auroc=round(patchcore_auroc, 4),
        drift_clean_alert=clean_alert,
        drift_defocus_alert=defocus_alert,
        drift_low_light_psi=round(low_psi, 4),
        drift_hsv_wasserstein=round(low_w, 4),
        adv_std_clean_acc=round(std_clean_acc, 4),
        adv_std_patched_acc=round(std_patched_acc, 4),
        adv_defended_patched_acc=round(defended_acc, 4),
        subgroup_std_worst_acc=round(min(std_accs), 4),
        subgroup_hardened_worst_acc=round(min(hard_accs), 4),
        subgroup_hardened_acc_gap=round(max(hard_accs) - min(hard_accs), 4),
        subgroup_hardened_fpr_gap=round(max(hard_fprs) - min(hard_fprs), 4),
    )


def audit_safetensors_checkpoints(
    pose_model: nn.Module,
    action_model: nn.Module,
    pose_probe: torch.Tensor,
    action_probe: torch.Tensor,
    output_dir: Path,
) -> SafeTensorsAudit:
    """Persist pose & action models to SafeTensors, hash SHA-256, and verify <1e-6 reload parity."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_path = output_dir / "pose_heatmap_model.safetensors"
    action_path = output_dir / "action_2plus1d_model.safetensors"

    save_file({k: v.detach().cpu().contiguous() for k, v in pose_model.state_dict().items()}, str(pose_path))
    save_file({k: v.detach().cpu().contiguous() for k, v in action_model.state_dict().items()}, str(action_path))

    pose_sha = hashlib.sha256(pose_path.read_bytes()).hexdigest()
    action_sha = hashlib.sha256(action_path.read_bytes()).hexdigest()

    pose_cls = type(pose_model)
    action_cls = type(action_model)
    pose_reloaded = pose_cls().eval()
    action_reloaded = action_cls().eval()
    pose_reloaded.load_state_dict(load_file(str(pose_path)))
    action_reloaded.load_state_dict(load_file(str(action_path)))

    with torch.no_grad():
        pose_diff = float(torch.max(torch.abs(pose_model(pose_probe) - pose_reloaded(pose_probe))).item())
        action_diff = float(torch.max(torch.abs(action_model(action_probe) - action_reloaded(action_probe))).item())

    return SafeTensorsAudit(
        pose_sha256=pose_sha,
        action_sha256=action_sha,
        pose_reload_max_diff=pose_diff,
        action_reload_max_diff=action_diff,
        reload_parity_passed=bool(pose_diff < 1e-6 and action_diff < 1e-6),
    )
