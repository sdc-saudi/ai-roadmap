"""PyTorch Multi-Scale `FPN` Detector + `U-Net` Segmenter with `SafeTensors` & `ONNX Runtime` gates."""

from __future__ import annotations

import hashlib
import os
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torchvision.ops import FeaturePyramidNetwork, batched_nms, generalized_box_iou, sigmoid_focal_loss

from .dataset import apply_synchronized_v2_flip
from .schemas import CapstoneP2Config, ONNXParityManifest, SafeTensorsManifest

torch.set_num_threads(1)

FPN_STRIDES = (4, 8, 16)
FPN_KEYS = ("c2", "c3", "c4")


def build_fpn_anchor_points(frame_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(N_total, 2)` `(cx, cy)` pixel grid centers and `(N_total,)` strides across P2/P3/P4."""
    centers_list: list[torch.Tensor] = []
    strides_list: list[torch.Tensor] = []
    for stride in FPN_STRIDES:
        grid_h = frame_size // stride
        grid_w = frame_size // stride
        ys = (torch.arange(grid_h, dtype=torch.float32) + 0.5) * float(stride)
        xs = (torch.arange(grid_w, dtype=torch.float32) + 0.5) * float(stride)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        centers_list.append(pts)
        strides_list.append(torch.full((pts.shape[0],), float(stride), dtype=torch.float32))
    return torch.cat(centers_list, dim=0), torch.cat(strides_list, dim=0)


class CompactFPNDetector(nn.Module):
    """Multi-scale anchor-free PyTorch detector powered by `torchvision.ops.FeaturePyramidNetwork`."""

    def __init__(self, num_classes: int = 3, fpn_channels: int = 16) -> None:
        super().__init__()
        self.num_classes = num_classes
        # Stride-4 stage (C2) with GroupNorm for fast multi-scale gradient flow
        self.stage_c2 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
        )
        # Stride-8 stage (C3)
        self.stage_c3 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
        )
        # Stride-16 stage (C4)
        self.stage_c4 = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[16, 24, 32],
            out_channels=fpn_channels,
        )
        self.towers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(4, fpn_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(3)
            ]
        )
        self.cls_heads = nn.ModuleList([nn.Conv2d(fpn_channels, num_classes, kernel_size=1) for _ in range(3)])
        self.box_heads = nn.ModuleList([nn.Conv2d(fpn_channels, 4, kernel_size=1) for _ in range(3)])
        with torch.no_grad():
            for ch_head in self.cls_heads:
                ch_head.bias.fill_(-2.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cls_logits [B, N, C], box_ltrb_strides [B, N, 4])` across pyramid levels."""
        c2 = self.stage_c2(x)
        c3 = self.stage_c3(c2)
        c4 = self.stage_c4(c3)
        pyramid = self.fpn(OrderedDict([("c2", c2), ("c3", c3), ("c4", c4)]))

        cls_outputs: list[torch.Tensor] = []
        box_outputs: list[torch.Tensor] = []
        for lvl_idx, key in enumerate(FPN_KEYS):
            feat = self.towers[lvl_idx](pyramid[key])
            cls_l = self.cls_heads[lvl_idx](feat).flatten(2).transpose(1, 2)
            box_l = F.softplus(self.box_heads[lvl_idx](feat)).flatten(2).transpose(1, 2)
            cls_outputs.append(cls_l)
            box_outputs.append(box_l)
        return torch.cat(cls_outputs, dim=1), torch.cat(box_outputs, dim=1)


class CompactUNetSegmenter(nn.Module):
    """Encoder-decoder `U-Net` with skip connections for 4-class dense pixel segmentation (`bg + 3`)."""

    def __init__(self, out_classes: int = 4, base_ch: int = 10) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, base_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, base_ch),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(4, base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, base_ch),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(base_ch, out_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        b = self.bottleneck(F.max_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


def _ltrb_to_xyxy(centers: torch.Tensor, strides: torch.Tensor, ltrb: torch.Tensor, frame_size: int) -> torch.Tensor:
    """Decode normalized `(l, t, r, b)` offsets from anchor points into `[x1, y1, x2, y2]`."""
    px = ltrb * strides[:, None]
    x1 = (centers[:, 0] - px[:, 0]).clamp(0.0, float(frame_size))
    y1 = (centers[:, 1] - px[:, 1]).clamp(0.0, float(frame_size))
    x2 = (centers[:, 0] + px[:, 2]).clamp(0.0, float(frame_size))
    y2 = (centers[:, 1] + px[:, 3]).clamp(0.0, float(frame_size))
    # Guarantee strictly valid non-degenerate boxes (`x2 > x1 + 1e-2`) for `generalized_box_iou`
    x2 = torch.maximum(x2, x1 + 0.5)
    y2 = torch.maximum(y2, y1 + 0.5)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _build_fpn_targets(
    boxes_batch: list[torch.Tensor],
    labels_batch: list[torch.Tensor],
    frame_size: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each ground-truth box to its scale-matched FPN level (`P2=S, P3=M, P4=L`) center neighborhood."""
    centers, strides = build_fpn_anchor_points(frame_size)
    n_pts = centers.shape[0]
    bsz = len(boxes_batch)

    cls_target = torch.zeros((bsz, n_pts, num_classes), dtype=torch.float32)
    box_target_xyxy = torch.zeros((bsz, n_pts, 4), dtype=torch.float32)
    pos_mask = torch.zeros((bsz, n_pts), dtype=torch.bool)

    level_slices: dict[int, tuple[int, int]] = {}
    offset = 0
    for s in FPN_STRIDES:
        cnt = (frame_size // s) ** 2
        level_slices[s] = (offset, offset + cnt)
        offset += cnt

    scale_factor = (frame_size / 64.0) ** 2
    for b_idx in range(bsz):
        boxes = boxes_batch[b_idx]
        labels = labels_batch[b_idx]
        for box, lbl in zip(boxes, labels, strict=True):
            w = float(box[2] - box[0])
            h = float(box[3] - box[1])
            area = w * h
            if area < 144.0 * scale_factor:
                target_stride = 4
            elif area < 324.0 * scale_factor:
                target_stride = 8
            else:
                target_stride = 16

            lo, hi = level_slices[target_stride]
            lvl_centers = centers[lo:hi]
            cx = 0.5 * float(box[0] + box[2])
            cy = 0.5 * float(box[1] + box[3])
            dists = (lvl_centers[:, 0] - cx) ** 2 + (lvl_centers[:, 1] - cy) ** 2
            best_local = int(dists.argmin().item())

            cls_idx = int(lbl.item()) - 1
            g_idx = lo + best_local
            cls_target[b_idx, g_idx, cls_idx] = 1.0
            box_target_xyxy[b_idx, g_idx] = box
            pos_mask[b_idx, g_idx] = True

    return cls_target, box_target_xyxy, pos_mask


def soft_dice_loss(logits: torch.Tensor, target_mask: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    """Multi-class differentiable Soft Dice loss over foreground classes `1..C-1`."""
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target_mask, num_classes=num_classes).permute(0, 3, 1, 2).float()
    # Focus Dice on foreground object masks (classes 1..3)
    p_fg = probs[:, 1:]
    t_fg = one_hot[:, 1:]
    inter = (p_fg * t_fg).sum(dim=(0, 2, 3))
    denom = p_fg.sum(dim=(0, 2, 3)) + t_fg.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + 1.0) / (denom + 1.0)
    return 1.0 - dice.mean()


def train_detector_and_segmenter(
    train_frames: list[dict[str, Any]],
    config: CapstoneP2Config,
) -> tuple[CompactFPNDetector, CompactUNetSegmenter]:
    """Train `CompactFPNDetector` (BCE + `GIoU`) and `CompactUNetSegmenter` (CE + Soft Dice) with `v2` aug."""
    torch.manual_seed(config.seed)
    S = config.frame_size
    centers, strides = build_fpn_anchor_points(S)

    # Pre-build base + horizontally flipped `transforms.v2` training set
    imgs_list: list[torch.Tensor] = []
    boxes_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []

    for idx, fr in enumerate(train_frames):
        im_t = torch.from_numpy(fr["image_rgb"]).permute(2, 0, 1).float() / 255.0
        bx_t = torch.from_numpy(fr["boxes"]).float()
        lb_t = torch.from_numpy(fr["labels"]).long()
        mk_t = torch.from_numpy(fr["mask"]).long()
        imgs_list.append(im_t)
        boxes_list.append(bx_t)
        labels_list.append(lb_t)
        masks_list.append(mk_t)

        if idx % 2 == 0:
            fim, fbx, fmk = apply_synchronized_v2_flip(im_t, bx_t, mk_t, p_flip=1.0)
            imgs_list.append(fim)
            boxes_list.append(fbx)
            labels_list.append(lb_t)
            masks_list.append(fmk)

    x_all = torch.stack(imgs_list, dim=0)
    m_all = torch.stack(masks_list, dim=0)
    cls_tgt_all, box_tgt_all, pos_mask_all = _build_fpn_targets(
        boxes_list,
        labels_list,
        frame_size=S,
        num_classes=config.num_classes,
    )

    detector = CompactFPNDetector(num_classes=config.num_classes)
    det_opt = torch.optim.AdamW(detector.parameters(), lr=config.lr, weight_decay=1e-4)

    n_samples = x_all.shape[0]
    batch_size = 8
    detector.train()
    for _ in range(config.det_epochs):
        perm = torch.randperm(n_samples)
        for st in range(0, n_samples, batch_size):
            ib = perm[st : st + batch_size]
            cls_logits, box_ltrb = detector(x_all[ib])
            pm = pos_mask_all[ib]
            num_pos = max(float(pm.sum().item()), 1.0)
            loss_cls = (
                sigmoid_focal_loss(
                    cls_logits,
                    cls_tgt_all[ib],
                    alpha=0.65,
                    gamma=2.0,
                    reduction="sum",
                )
                / num_pos
            )

            if pm.any():
                b_indices, pt_indices = torch.where(pm)
                pred_xyxy = _ltrb_to_xyxy(
                    centers[pt_indices],
                    strides[pt_indices],
                    box_ltrb[b_indices, pt_indices],
                    frame_size=S,
                )
                gt_xyxy = box_tgt_all[ib][b_indices, pt_indices]
                giou_diag = torch.diagonal(generalized_box_iou(pred_xyxy, gt_xyxy))
                loss_box = (1.0 - giou_diag).mean() + 0.12 * F.smooth_l1_loss(pred_xyxy, gt_xyxy)
            else:
                loss_box = cls_logits.sum() * 0.0

            loss = loss_cls + 1.8 * loss_box
            det_opt.zero_grad()
            loss.backward()
            det_opt.step()

    segmenter = CompactUNetSegmenter(out_classes=config.num_classes + 1)
    seg_opt = torch.optim.AdamW(segmenter.parameters(), lr=config.lr, weight_decay=1e-4)
    class_weights = torch.tensor([0.55, 2.4, 1.9, 1.5], dtype=torch.float32)
    segmenter.train()
    for _ in range(config.seg_epochs):
        perm = torch.randperm(n_samples)
        for st in range(0, n_samples, batch_size):
            ib = perm[st : st + batch_size]
            seg_logits = segmenter(x_all[ib])
            loss_seg = F.cross_entropy(seg_logits, m_all[ib], weight=class_weights) + soft_dice_loss(
                seg_logits, m_all[ib], num_classes=config.num_classes + 1
            )
            seg_opt.zero_grad()
            loss_seg.backward()
            seg_opt.step()

    detector.eval()
    segmenter.eval()
    return detector, segmenter


def decode_fpn_detections_batch(
    detector: CompactFPNDetector,
    images_rgb: list[np.ndarray],
    score_thresh: float = 0.20,
    nms_iou_thresh: float = 0.40,
) -> list[dict[str, np.ndarray]]:
    """Run FPN detector in ONE batched forward pass and filter each frame via `batched_nms`."""
    if not images_rgb:
        return []
    H, _W, _ = images_rgb[0].shape
    centers, strides = build_fpn_anchor_points(H)
    batch_x = torch.stack([torch.from_numpy(im).permute(2, 0, 1).float() / 255.0 for im in images_rgb], dim=0)

    detector.eval()
    results: list[dict[str, np.ndarray]] = []
    with torch.no_grad():
        cls_logits, box_ltrb = detector(batch_x)
        probs_batch = torch.sigmoid(cls_logits)
        for b_idx in range(batch_x.shape[0]):
            probs = probs_batch[b_idx]
            decoded_boxes = _ltrb_to_xyxy(centers, strides, box_ltrb[b_idx], frame_size=H)
            scores_flat, cls_zero_idx = probs.max(dim=-1)
            keep_mask = scores_flat >= score_thresh
            if not keep_mask.any():
                results.append(
                    {
                        "boxes": np.zeros((0, 4), dtype=np.float32),
                        "scores": np.zeros((0,), dtype=np.float32),
                        "labels": np.zeros((0,), dtype=np.int64),
                    }
                )
                continue
            cand_boxes = decoded_boxes[keep_mask]
            cand_scores = scores_flat[keep_mask]
            cand_labels = cls_zero_idx[keep_mask] + 1
            kept_idx = batched_nms(cand_boxes, cand_scores, cand_labels, iou_threshold=nms_iou_thresh)[:6]
            results.append(
                {
                    "boxes": cand_boxes[kept_idx].numpy().astype(np.float32),
                    "scores": cand_scores[kept_idx].numpy().astype(np.float32),
                    "labels": cand_labels[kept_idx].numpy().astype(np.int64),
                }
            )
    return results


def decode_fpn_detections(
    detector: CompactFPNDetector,
    image_rgb: np.ndarray,
    score_thresh: float = 0.20,
    nms_iou_thresh: float = 0.40,
) -> dict[str, np.ndarray]:
    """Run FPN detector on one RGB frame and filter multi-scale boxes via `torchvision.ops.batched_nms`."""
    return decode_fpn_detections_batch(
        detector,
        [image_rgb],
        score_thresh=score_thresh,
        nms_iou_thresh=nms_iou_thresh,
    )[0]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def save_and_verify_safetensors_models(
    detector: CompactFPNDetector,
    segmenter: CompactUNetSegmenter,
    sample_input: torch.Tensor,
    output_dir: Path,
    num_classes: int = 3,
) -> SafeTensorsManifest:
    """Save FPN & U-Net via `safetensors.torch`, hash with SHA-256, reload, and verify `< 1e-6` parity."""
    output_dir.mkdir(parents=True, exist_ok=True)
    det_path = output_dir / "fpn_detector.safetensors"
    seg_path = output_dir / "unet_segmenter.safetensors"

    save_file(detector.state_dict(), str(det_path))
    save_file(segmenter.state_dict(), str(seg_path))

    det_reload = CompactFPNDetector(num_classes=num_classes)
    det_reload.load_state_dict(load_file(str(det_path)))
    det_reload.eval()

    seg_reload = CompactUNetSegmenter(out_classes=num_classes + 1)
    seg_reload.load_state_dict(load_file(str(seg_path)))
    seg_reload.eval()

    detector.eval()
    segmenter.eval()
    with torch.no_grad():
        c_orig, b_orig = detector(sample_input)
        c_new, b_new = det_reload(sample_input)
        det_diff = float(max((c_orig - c_new).abs().max().item(), (b_orig - b_new).abs().max().item()))

        s_orig = segmenter(sample_input)
        s_new = seg_reload(sample_input)
        seg_diff = float((s_orig - s_new).abs().max().item())

    return SafeTensorsManifest(
        detector_sha256=_sha256_file(det_path),
        segmenter_sha256=_sha256_file(seg_path),
        detector_reload_max_diff=det_diff,
        segmenter_reload_max_diff=seg_diff,
        reload_parity_passed=(det_diff < 1e-6 and seg_diff < 1e-6),
    )


def export_and_verify_onnx_models(
    detector: CompactFPNDetector,
    segmenter: CompactUNetSegmenter,
    sample_input: torch.Tensor,
    output_dir: Path,
    opset_version: int = 17,
) -> ONNXParityManifest:
    """Export FPN & U-Net to ONNX and verify `< 1e-4` numerical parity via `onnxruntime.InferenceSession`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    det_onnx = output_dir / "fpn_detector.onnx"
    seg_onnx = output_dir / "unet_segmenter.onnx"

    detector.eval()
    segmenter.eval()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        with torch.no_grad():
            torch.onnx.export(
                detector,
                (sample_input,),
                str(det_onnx),
                input_names=["images"],
                output_names=["cls_logits", "box_offsets"],
                opset_version=opset_version,
                do_constant_folding=False,
                dynamo=False,
            )
            torch.onnx.export(
                segmenter,
                (sample_input,),
                str(seg_onnx),
                input_names=["images"],
                output_names=["mask_logits"],
                opset_version=opset_version,
                do_constant_folding=False,
                dynamo=False,
            )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1

    det_sess = ort.InferenceSession(
        str(det_onnx),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    seg_sess = ort.InferenceSession(
        str(seg_onnx),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    inp_np = sample_input.detach().numpy()
    ort_cls, ort_box = det_sess.run(None, {"images": inp_np})
    ort_seg = seg_sess.run(None, {"images": inp_np})[0]

    with torch.no_grad():
        pt_cls, pt_box = detector(sample_input)
        pt_seg = segmenter(sample_input)

    det_diff = float(
        max(
            np.max(np.abs(pt_cls.numpy() - ort_cls)),
            np.max(np.abs(pt_box.numpy() - ort_box)),
        )
    )
    seg_diff = float(np.max(np.abs(pt_seg.numpy() - ort_seg)))

    return ONNXParityManifest(
        opset_version=opset_version,
        detector_onnx_max_diff=det_diff,
        segmenter_onnx_max_diff=seg_diff,
        onnx_parity_passed=(det_diff < 1e-4 and seg_diff < 1e-4),
    )
