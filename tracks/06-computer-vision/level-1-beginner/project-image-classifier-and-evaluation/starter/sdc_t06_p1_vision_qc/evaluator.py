"""Grad-CAM foreground attribution, cv2 corruption-slice robustness, ECE & release-gate evaluator."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .ingestion import (
    CLASS_NAMES,
    generate_debiased_inspection_dataset,
    verify_exif_tag6_roundtrip,
    verify_no_color_luminance_shortcut,
)
from .models import (
    CompactVisionQCCNN,
    build_transforms_v2,
    extract_classical_cv2_hog_features,
    rgb_uint8_to_chw_tensor,
    save_and_verify_safetensors,
    train_classical_hog_baseline,
    train_pytorch_cnn_v2,
    verify_torchvision_backbone_contract,
)
from .schemas import (
    ModelComparisonEntry,
    ReleaseGateDecision,
    SliceMetrics,
    VisionQCConfig,
    VisionQCReport,
)

cv2.setNumThreads(1)
torch.set_num_threads(1)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over ``n_bins`` uniform confidence intervals."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(accs[in_bin].mean()) - float(confs[in_bin].mean()))
    return round(float(ece), 4)


def apply_qc_corruption(images_u8: np.ndarray, slice_name: str, seed: int = 42) -> np.ndarray:
    """Apply real ``cv2`` industrial inspection corruptions: clean, blur, low_light, occlusion."""
    if slice_name == "clean":
        return images_u8.copy()
    rng = np.random.default_rng(seed)
    out = np.empty_like(images_u8)
    for i, img in enumerate(images_u8):
        if slice_name == "blur":
            out[i] = cv2.GaussianBlur(img, (5, 5), sigmaX=1.6)
        elif slice_name == "low_light":
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 2.2) * 255.0, 0, 255).astype(np.uint8)
            out[i] = cv2.LUT(img, lut)
        elif slice_name == "occlusion":
            occ = img.copy()
            h, w = occ.shape[:2]
            x0 = int(rng.integers(w // 4, w // 2))
            y0 = int(rng.integers(h // 4, h // 2))
            cv2.rectangle(occ, (x0, y0), (min(w - 1, x0 + 11), min(h - 1, y0 + 11)), (30, 30, 30), -1)
            out[i] = occ
        else:
            raise ValueError(f"Unknown corruption slice: {slice_name!r}")
    return out


def compute_gradcam_fg_ratio(
    model: CompactVisionQCCNN,
    test_split: dict[str, np.ndarray],
    max_samples: int = 24,
) -> float:
    """Compute mean Grad-CAM foreground attribution mass ratio via PyTorch forward/backward hooks."""
    model.eval()
    _, eval_tf = build_transforms_v2()
    n = min(max_samples, len(test_split["labels"]))
    x_all = eval_tf(rgb_uint8_to_chw_tensor(test_split["images"][:n]))
    h, w = int(x_all.shape[-2]), int(x_all.shape[-1])
    ratios: list[float] = []

    for i in range(n):
        acts: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []

        h_f = model.last_conv.register_forward_hook(
            lambda _m, _inp, out, buf=acts: buf.append(out.detach())
        )
        h_b = model.last_conv.register_full_backward_hook(
            lambda _m, _gi, go, buf=grads: buf.append(go[0].detach())
        )
        try:
            xi = x_all[i : i + 1].detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(xi)
            cls_id = int(test_split["labels"][i])
            logits[0, cls_id].backward()
        finally:
            h_f.remove()
            h_b.remove()

        act = acts[0][0]
        grad = grads[0][0]
        alpha = grad.mean(dim=(1, 2))
        cam = torch.relu(torch.sum(alpha[:, None, None] * act, dim=0)).cpu().numpy().astype(np.float32)
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        cmax = float(cam_up.max())
        if cmax > 1e-8:
            cam_up = cam_up / cmax

        # Slightly dilate foreground mask by 2px to account for 4x stride coarseness of 12x12 CAM
        fg_mask = cv2.dilate(test_split["fg_masks"][i].astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
        ratios.append(float((cam_up * fg_mask).sum()) / (float(cam_up.sum()) + 1e-8))

    return round(float(np.mean(ratios)), 4)


def evaluate_vision_qc_pipeline(
    config: VisionQCConfig | None = None,
    *,
    output_dir: Path,
) -> VisionQCReport:
    """Run the full Vision QC Capstone pipeline end-to-end and return a structured Pydantic report."""
    cfg = config or VisionQCConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. EXIF Tag-6 round-trip check & debiased dataset + anti-shortcut/pHash audit
    exif_audit = verify_exif_tag6_roundtrip()
    splits = generate_debiased_inspection_dataset(
        n_train_per_class=cfg.n_train_per_class,
        n_val_per_class=cfg.n_val_per_class,
        n_test_per_class=cfg.n_test_per_class,
        image_size=cfg.image_size,
        seed=cfg.seed,
    )
    leakage_audit = verify_no_color_luminance_shortcut(
        splits["train"],
        splits["test"],
        phash_threshold=cfg.phash_threshold,
        max_color_probe_acc=cfg.max_color_probe_acc,
    )

    # 2. Train Classical cv2 HOG + LogisticRegression baseline
    hog_clf, hog_secs, hog_dim = train_classical_hog_baseline(splits["train"], seed=cfg.seed)
    x_te_hog = extract_classical_cv2_hog_features(splits["test"]["images"])
    hog_probs = hog_clf.predict_proba(x_te_hog)
    hog_preds = hog_probs.argmax(axis=1)
    y_te = splits["test"]["labels"]
    hog_entry = ModelComparisonEntry(
        model_name="cv2_hog_morph_logreg",
        clean_accuracy=round(float((hog_preds == y_te).mean()), 4),
        clean_macro_f1=round(float(f1_score(y_te, hog_preds, average="macro", zero_division=0)), 4),
        clean_ece=compute_ece(hog_probs, y_te),
        train_seconds=hog_secs,
        params_or_features=hog_dim,
    )

    # 3. Train Compact PyTorch CNN with transforms.v2 + SafeTensors SHA-256 reload check
    cnn_model, cnn_secs, cnn_params = train_pytorch_cnn_v2(splits["train"], splits["val"], cfg)
    _, eval_tf = build_transforms_v2()
    x_te_clean = eval_tf(rgb_uint8_to_chw_tensor(splits["test"]["images"]))
    reloaded_cnn, ckpt_manifest = save_and_verify_safetensors(
        cnn_model,
        x_te_clean[:16],
        output_dir / "vision_qc_cnn.safetensors",
    )

    # 4. Evaluate reloaded CNN across clean + 3 cv2 corruption slices
    slice_results: dict[str, SliceMetrics] = {}
    for idx, s_name in enumerate(("clean", "blur", "low_light", "occlusion")):
        corrupted = apply_qc_corruption(splits["test"]["images"], s_name, seed=cfg.seed + 50 + idx)
        x_s = eval_tf(rgb_uint8_to_chw_tensor(corrupted))
        with torch.inference_mode():
            probs = F.softmax(reloaded_cnn(x_s), dim=1).numpy()
        preds = probs.argmax(axis=1)
        slice_results[s_name] = SliceMetrics(
            accuracy=round(float((preds == y_te).mean()), 4),
            macro_f1=round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
            ece=compute_ece(probs, y_te),
        )

    cnn_clean = slice_results["clean"]
    cnn_entry = ModelComparisonEntry(
        model_name="pytorch_transforms_v2_cnn",
        clean_accuracy=cnn_clean.accuracy,
        clean_macro_f1=cnn_clean.macro_f1,
        clean_ece=cnn_clean.ece,
        train_seconds=cnn_secs,
        params_or_features=cnn_params,
    )

    # 5. Real Grad-CAM foreground attribution audit & torchvision backbone contract check
    fg_ratio = compute_gradcam_fg_ratio(reloaded_cnn, splits["test"], max_samples=24)
    tv_bb_info = verify_torchvision_backbone_contract(num_classes=len(CLASS_NAMES))

    # 6. Automated Release Gate Decision
    checks = {
        "exif_safe": exif_audit.exif_tag6_fixed,
        "color_shortcut_free": leakage_audit.color_shortcut_free,
        "phash_leakage_free": leakage_audit.phash_leakage_free,
        "reload_parity_ok": ckpt_manifest.reload_parity_passed,
        "clean_f1_ok": cnn_clean.macro_f1 >= cfg.min_clean_macro_f1,
        "gradcam_fg_ok": fg_ratio >= cfg.min_gradcam_fg_ratio,
        "calibration_ece_ok": cnn_clean.ece <= cfg.max_clean_ece,
    }
    failed = [k for k, ok in checks.items() if not ok]
    gate = ReleaseGateDecision(
        **checks,
        passed=(len(failed) == 0),
        failed_checks=failed,
    )

    return VisionQCReport(
        config=cfg,
        exif_audit=exif_audit,
        leakage_audit=leakage_audit,
        models=[hog_entry, cnn_entry],
        checkpoint=ckpt_manifest,
        gradcam_fg_attribution_ratio=fg_ratio,
        corruption_slices=slice_results,
        torchvision_backbone_verified=tv_bb_info,
        release_gate=gate,
    )
