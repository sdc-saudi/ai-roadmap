"""Track 06 / Station 07b — Open-Vocabulary Detection (CLIP vs SigLIP) & SAM 2 Memory-Attention Propagation.

Strictly offline, deterministic, CPU/GPU-compatible computer vision lab using real Hugging Face
transformers (CLIPConfig + CLIPTextConfig + CLIPTextModel instantiated from scratch with zero
downloads), PyTorch, torchvision.ops (batched_nms, box_iou), OpenCV, NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import patches
from torchvision.ops import batched_nms, box_iou
from transformers import CLIPTextConfig, CLIPTextModel

cv2.setNumThreads(1)
torch.set_num_threads(1)

COLORS: tuple[str, ...] = ("red", "blue", "green", "yellow")
SHAPES: tuple[str, ...] = ("circle", "square", "triangle")
COLOR_RGB_MAP: dict[str, tuple[int, int, int]] = {
    "red": (222, 48, 48),
    "blue": (42, 114, 228),
    "green": (40, 182, 86),
    "yellow": (240, 198, 38),
}
VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<bos>": 1,
    "a": 2,
    "red": 3,
    "blue": 4,
    "green": 5,
    "yellow": 6,
    "circle": 7,
    "square": 8,
    "triangle": 9,
    "<eos>": 15,
}
UNSEEN_NOVEL_PROMPTS: tuple[str, ...] = ("yellow triangle", "green square")


@dataclass(frozen=True)
class OpenVocabSAM2Config:
    """Configuration for deterministic Track 06 / Station 07b experiments."""

    seed: int = 42
    crop_size: int = 24
    dual_encoder_epochs: int = 64
    sam_image_size: int = 64
    sam_train_scenes: int = 6
    sam_epochs: int = 16
    video_frames: int = 8
    video_train_epochs: int = 8
    memory_bank_size: int = 3


# ---------------------------------------------------------------------------
# 1. Offline Vision-Text Dual Encoder: CLIP InfoNCE vs. SigLIP Pairwise Sigmoid Loss
# ---------------------------------------------------------------------------
def tokenize_prompt(prompt: str, max_len: int = 4) -> list[int]:
    """Deterministic compact tokenizer mapping '{color} {shape}' prompts to fixed token IDs."""
    tokens = [VOCAB["<bos>"]]
    for word in prompt.lower().split():
        if word in VOCAB:
            tokens.append(VOCAB[word])
    tokens.append(VOCAB["<eos>"])
    while len(tokens) < max_len:
        tokens.append(VOCAB["<pad>"])
    return tokens[:max_len]


def render_object_crop(
    color_name: str,
    shape_name: str,
    crop_size: int = 32,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a 32x32 RGB object crop with crisp color + geometric shape cues and controlled jitter."""
    gen = rng or np.random.default_rng(0)
    bg_val = int(gen.integers(22, 38))
    img = np.full((crop_size, crop_size, 3), bg_val, dtype=np.float32)
    img += gen.normal(0.0, 3.0, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    base_rgb = np.array(COLOR_RGB_MAP[color_name], dtype=np.float32)
    jittered = np.clip(base_rgb + gen.uniform(-10.0, 10.0, size=3), 0, 255).astype(int)
    col = (int(jittered[0]), int(jittered[1]), int(jittered[2]))

    cx = crop_size // 2 + int(gen.integers(-1, 2))
    cy = crop_size // 2 + int(gen.integers(-1, 2))
    rad = crop_size // 3

    if shape_name == "circle":
        cv2.circle(img, (cx, cy), rad, col, thickness=3)
    elif shape_name == "square":
        cv2.rectangle(img, (cx - rad, cy - rad), (cx + rad, cy + rad), col, thickness=-1)
    else:
        pts = np.array(
            [[cx, cy - rad], [cx - rad, cy + rad], [cx + rad, cy + rad]],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(img, pts, col)
    return img


class OfflineDualEncoder(nn.Module):
    """Compact offline Vision-Text dual encoder pairing a ConvNet image tower with HF CLIPTextModel."""

    def __init__(self, embed_dim: int = 32) -> None:
        super().__init__()
        # Disentangled shape ConvNet (luminance) + color projection -> clean compositional zero-shot transfer!
        self.shape_conv = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, stride=2, padding=1),  # 24 -> 12
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),  # 12 -> 6
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
        )
        self.shape_proj = nn.Linear(16 * 9, embed_dim, bias=False)
        self.color_proj = nn.Sequential(
            nn.Linear(6, 24),
            nn.ReLU(inplace=True),
            nn.Linear(24, embed_dim, bias=False),
        )

        # Genuine Hugging Face transformers.CLIPTextModel instantiated strictly offline from config!
        text_cfg = CLIPTextConfig(
            vocab_size=16,
            hidden_size=embed_dim,
            intermediate_size=embed_dim * 2,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=8,
            eos_token_id=VOCAB["<eos>"],
            pad_token_id=VOCAB["<pad>"],
            bos_token_id=VOCAB["<bos>"],
        )
        self.text_encoder = CLIPTextModel(text_cfg)
        self.text_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.5))

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Luminance channel for color-invariant shape recognition
        luma = pixel_values.mean(dim=1, keepdim=True)
        shape_grid = F.adaptive_avg_pool2d(self.shape_conv(luma), (3, 3)).flatten(1)
        # Global mean & max RGB capture foreground color cleanly independent of shape
        rgb_stats = torch.cat([pixel_values.mean(dim=(2, 3)), pixel_values.amax(dim=(2, 3))], dim=-1)
        # Equal-norm blend ensures color (50%) and shape (50%) compose symmetrically for unseen queries!
        s_vec = F.normalize(self.shape_proj(shape_grid), dim=-1)
        c_vec = F.normalize(self.color_proj(rgb_stats), dim=-1)
        return F.normalize(s_vec + c_vec, dim=-1)

    def encode_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.text_encoder(input_ids=input_ids)
        # Compositional token embedding sum + light Transformer context enables unseen color+shape zero-shot!
        tok_emb = self.text_encoder.text_model.embeddings.token_embedding(input_ids)
        content_mask = ((input_ids >= 3) & (input_ids <= 9)).unsqueeze(-1).float()
        additive = (tok_emb * content_mask).sum(dim=1) / content_mask.sum(dim=1).clamp(min=1.0)
        fused = additive + 0.05 * out.pooler_output
        return F.normalize(self.text_proj(fused), dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_image(pixel_values), self.encode_text(input_ids)


def clip_infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Softmax Contrastive InfoNCE Loss (CLIP, Radford et al. 2021)."""
    scale = logit_scale.exp().clamp(max=50.0)
    logits = scale * (image_embeds @ text_embeds.T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def siglip_pairwise_sigmoid_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_bias: torch.Tensor,
) -> torch.Tensor:
    """Pairwise Sigmoid Contrastive Loss (SigLIP, Zhai et al. 2023) decoupled from global batch softmax."""
    scale = logit_scale.exp().clamp(max=50.0)
    logits = scale * (image_embeds @ text_embeds.T) + logit_bias
    bsz = logits.shape[0]
    targets = 2.0 * torch.eye(bsz, device=logits.device, dtype=logits.dtype) - 1.0
    return -F.logsigmoid(targets * logits).sum() / bsz


def train_clip_vs_siglip_open_vocab(cfg: OpenVocabSAM2Config) -> dict[str, Any]:
    """Train offline Vision-Text dual encoder with CLIP InfoNCE vs SigLIP and ground unseen novel prompts."""
    rng = np.random.default_rng(cfg.seed)
    all_prompts = [f"{c} {s}" for c in COLORS for s in SHAPES]
    seen_prompts = [p for p in all_prompts if p not in UNSEEN_NOVEL_PROMPTS]

    train_imgs_list: list[np.ndarray] = []
    train_toks_list: list[list[int]] = []
    for prompt in seen_prompts:
        color_name, shape_name = prompt.split()
        for _ in range(5):
            train_imgs_list.append(render_object_crop(color_name, shape_name, cfg.crop_size, rng))
            train_toks_list.append(tokenize_prompt(prompt))

    eval_imgs_list: list[np.ndarray] = []
    eval_labels_list: list[int] = []
    for p_idx, prompt in enumerate(all_prompts):
        color_name, shape_name = prompt.split()
        for _ in range(4):
            eval_imgs_list.append(render_object_crop(color_name, shape_name, cfg.crop_size, rng))
            eval_labels_list.append(p_idx)

    train_px = torch.from_numpy(np.stack(train_imgs_list)).permute(0, 3, 1, 2).float() / 255.0
    train_ids = torch.tensor(train_toks_list, dtype=torch.long)
    eval_px = torch.from_numpy(np.stack(eval_imgs_list)).permute(0, 3, 1, 2).float() / 255.0
    eval_labels = np.array(eval_labels_list, dtype=np.int64)
    all_prompt_toks = torch.tensor([tokenize_prompt(p) for p in all_prompts], dtype=torch.long)
    color_vocab_toks = torch.tensor([tokenize_prompt(c) for c in COLORS], dtype=torch.long)
    shape_vocab_toks = torch.tensor([tokenize_prompt(s) for s in SHAPES], dtype=torch.long)
    seen_color_targets = torch.tensor([COLORS.index(p.split()[0]) for p in seen_prompts], dtype=torch.long)
    seen_shape_targets = torch.tensor([SHAPES.index(p.split()[1]) for p in seen_prompts], dtype=torch.long)

    models: dict[str, OfflineDualEncoder] = {}
    metrics_by_loss: dict[str, Any] = {}

    for loss_type in ("clip_infonce", "siglip_sigmoid"):
        torch.manual_seed(cfg.seed)
        model = OfflineDualEncoder(embed_dim=32)
        # Per Zhai et al. (2023) SigLIP Sec. 3: negative bias b0 = -2.2 with t0 = exp(1.5) ~= 4.5
        # and bias-free projection towers gives smooth immediate convergence with zero saddle collapse!
        logit_bias = nn.Parameter(torch.tensor(-2.2)) if loss_type == "siglip_sigmoid" else None
        param_groups: list[dict[str, Any]] = [
            {"params": [p for n, p in model.named_parameters() if n != "logit_scale"], "lr": 8.0e-3},
            {"params": [model.logit_scale], "lr": 1.2e-2},
        ]
        if logit_bias is not None:
            param_groups.append({"params": [logit_bias], "lr": 1.2e-2})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=5e-4)

        loss_curve: list[float] = []
        n_seen = len(seen_prompts)
        n_colors = len(COLORS)
        for epoch in range(cfg.dual_encoder_epochs):
            model.train()
            batch_idx = torch.tensor([p_i * 5 + (epoch % 5) for p_i in range(n_seen)])
            px_b = train_px[batch_idx]
            id_b = train_ids[batch_idx]
            optimizer.zero_grad()
            # Batch compound + color + shape prompts into a single CLIPTextModel forward pass (3x faster!)
            img_e = model.encode_image(px_b)
            joint_txt = model.encode_text(torch.cat([id_b, color_vocab_toks, shape_vocab_toks], dim=0))
            txt_e = joint_txt[:n_seen]
            c_txt = joint_txt[n_seen : n_seen + n_colors]
            s_txt = joint_txt[n_seen + n_colors :]
            if loss_type == "clip_infonce":
                loss_pair = clip_infonce_loss(img_e, txt_e, model.logit_scale)
            else:
                assert logit_bias is not None
                loss_pair = siglip_pairwise_sigmoid_loss(img_e, txt_e, model.logit_scale, logit_bias)
            # Multi-granularity caption supervision (color-only + shape-only, mirroring real web captions!)
            # Never pairs unseen combinations together while grounding individual attribute tokens cleanly.
            scale = model.logit_scale.exp().clamp(max=50.0)
            loss_attr = 0.5 * (
                F.cross_entropy(scale * (img_e @ c_txt.T), seen_color_targets)
                + F.cross_entropy(scale * (img_e @ s_txt.T), seen_shape_targets)
            )
            loss = loss_pair + 0.65 * loss_attr
            loss.backward()
            optimizer.step()
            loss_curve.append(round(float(loss_pair.item()), 4))

        model.eval()
        with torch.no_grad():
            img_e = model.encode_image(eval_px)
            txt_e = model.encode_text(all_prompt_toks)
            sim = (img_e @ txt_e.T).cpu().numpy()

            b4_img, b4_txt = model(train_px[:4], train_ids[:4])
            if loss_type == "clip_infonce":
                b4_loss = float(clip_infonce_loss(b4_img, b4_txt, model.logit_scale).item())
            else:
                assert logit_bias is not None
                b4_loss = float(siglip_pairwise_sigmoid_loss(b4_img, b4_txt, model.logit_scale, logit_bias).item())

        preds = np.argmax(sim, axis=1)
        unseen_ids = {all_prompts.index(p) for p in UNSEEN_NOVEL_PROMPTS}
        seen_mask = np.array([lbl not in unseen_ids for lbl in eval_labels])
        unseen_mask = ~seen_mask

        seen_acc = float((preds[seen_mask] == eval_labels[seen_mask]).mean())
        unseen_acc = float((preds[unseen_mask] == eval_labels[unseen_mask]).mean())
        sim_12x12 = np.stack([sim[i * 4 : (i + 1) * 4].mean(axis=0) for i in range(len(all_prompts))], axis=0)

        models[loss_type] = model
        metrics_by_loss[loss_type] = {
            "final_loss": loss_curve[-1],
            "small_batch_b4_loss": round(b4_loss, 4),
            "seen_top1_acc": round(seen_acc, 4),
            "unseen_novel_top1_acc": round(unseen_acc, 4),
            "loss_curve": loss_curve,
            "similarity_matrix": np.round(sim_12x12, 3).tolist(),
        }

    # Open-vocabulary region-to-text grounding over a 128x128 RGB scene containing 2 UNSEEN novel prompts!
    scene_size = 128
    scene_objects = [
        {"prompt": "red circle", "box": [12.0, 14.0, 44.0, 46.0]},
        {"prompt": "blue square", "box": [78.0, 14.0, 110.0, 46.0]},
        {"prompt": "yellow triangle", "box": [16.0, 76.0, 48.0, 108.0]},
        {"prompt": "green square", "box": [76.0, 76.0, 108.0, 108.0]},
    ]
    scene_rgb = np.full((scene_size, scene_size, 3), 30, dtype=np.float32)
    scene_rgb += rng.normal(0.0, 3.0, size=scene_rgb.shape).astype(np.float32)
    scene_rgb = np.clip(scene_rgb, 0, 255).astype(np.uint8)

    for obj in scene_objects:
        c_name, s_name = obj["prompt"].split()
        x1, y1, x2, y2 = [int(v) for v in obj["box"]]
        crop = render_object_crop(c_name, s_name, crop_size=x2 - x1, rng=rng)
        scene_rgb[y1:y2, x1:x2] = crop

    gray = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2GRAY)
    _, fg_bin = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    prop_boxes: list[list[float]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= 12 and h >= 12:
            pad = 5
            bx1, by1 = max(0, x - pad), max(0, y - pad)
            bx2, by2 = min(scene_size, x + w + pad), min(scene_size, y + h + pad)
            prop_boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
            prop_boxes.append(
                [
                    float(max(0, bx1 + 2)),
                    float(max(0, by1 - 2)),
                    float(min(scene_size, bx2 + 2)),
                    float(min(scene_size, by2 - 2)),
                ]
            )

    query_prompts = [o["prompt"] for o in scene_objects]
    query_toks = torch.tensor([tokenize_prompt(p) for p in query_prompts], dtype=torch.long)

    siglip_model = models["siglip_sigmoid"]
    siglip_model.eval()
    crop_tensors: list[torch.Tensor] = []
    for bx1, by1, bx2, by2 in prop_boxes:
        patch = scene_rgb[int(by1) : int(by2), int(bx1) : int(bx2)]
        resized = cv2.resize(patch, (cfg.crop_size, cfg.crop_size), interpolation=cv2.INTER_AREA)
        crop_tensors.append(torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0)

    with torch.no_grad():
        reg_feats = siglip_model.encode_image(torch.stack(crop_tensors))
        q_feats = siglip_model.encode_text(query_toks)
        reg_sim = reg_feats @ q_feats.T

    best_scores, best_labels = reg_sim.max(dim=1)
    boxes_t = torch.tensor(prop_boxes, dtype=torch.float32)
    keep = batched_nms(boxes_t, best_scores, best_labels, iou_threshold=0.45)

    grounded_dets: list[dict[str, Any]] = []
    for idx in keep.tolist():
        lbl = int(best_labels[idx].item())
        grounded_dets.append(
            {
                "prompt": query_prompts[lbl],
                "is_unseen_novel": query_prompts[lbl] in UNSEEN_NOVEL_PROMPTS,
                "score": round(float(best_scores[idx].item()), 4),
                "box": [round(float(v), 1) for v in prop_boxes[idx]],
            }
        )

    novel_ious: dict[str, float] = {}
    for obj in scene_objects:
        if obj["prompt"] not in UNSEEN_NOVEL_PROMPTS:
            continue
        gt_t = torch.tensor([obj["box"]], dtype=torch.float32)
        matching = [d for d in grounded_dets if d["prompt"] == obj["prompt"]]
        best_iou = 0.0
        for m in matching:
            best_iou = max(best_iou, float(box_iou(torch.tensor([m["box"]], dtype=torch.float32), gt_t).item()))
        novel_ious[obj["prompt"]] = round(best_iou, 4)

    return {
        "all_prompts": all_prompts,
        "unseen_novel_prompts": list(UNSEEN_NOVEL_PROMPTS),
        "clip_infonce": metrics_by_loss["clip_infonce"],
        "siglip_sigmoid": metrics_by_loss["siglip_sigmoid"],
        "grounding_scene_rgb": scene_rgb,
        "grounding_gt": scene_objects,
        "grounded_detections": grounded_dets,
        "novel_prompt_grounding_ious": novel_ious,
    }


# ---------------------------------------------------------------------------
# 2. Promptable Multi-Mask Decoder (Point + Box Prompts) + SAM 2 Streaming Memory Bank
# ---------------------------------------------------------------------------
class CompactPromptableMaskDecoder(nn.Module):
    """Compact SAM-style Promptable Mask Decoder taking image + point/box prompts -> 3 masks + IoU head."""

    def __init__(self, embed_dim: int = 24, num_multimasks: int = 3) -> None:
        super().__init__()
        self.num_multimasks = num_multimasks
        self.img_encoder = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.prompt_encoder = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, embed_dim, kernel_size=3, padding=1),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.up1 = nn.ConvTranspose2d(embed_dim, 12, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(12, 12, kernel_size=2, stride=2)
        self.mask_head = nn.Conv2d(12, num_multimasks, kernel_size=1)
        self.iou_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(embed_dim, num_multimasks),
            nn.Sigmoid(),
        )

    def forward(
        self,
        images: torch.Tensor,
        prompt_maps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_f = self.img_encoder(images)
        pm_small = F.interpolate(prompt_maps, size=img_f.shape[-2:], mode="bilinear", align_corners=False)
        p_f = self.prompt_encoder(pm_small)
        fused = self.fuse(torch.cat([img_f, p_f], dim=1))
        dec = F.relu(self.up1(fused))
        dec = F.relu(self.up2(dec))
        mask_logits = self.mask_head(dec)
        pred_ious = self.iou_head(fused)
        return mask_logits, pred_ious


def build_prompt_maps(
    image_size: int,
    pos_point: tuple[float, float],
    neg_point: tuple[float, float] | None = None,
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Encode positive point, negative point, and box prompt into a 3-channel spatial prompt tensor."""
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    px, py = pos_point
    pos_map = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * 4.5**2))

    if neg_point is not None:
        nx, ny = neg_point
        neg_map = np.exp(-((xx - nx) ** 2 + (yy - ny) ** 2) / (2.0 * 4.5**2))
    else:
        neg_map = np.zeros((image_size, image_size), dtype=np.float32)

    box_map = np.zeros((image_size, image_size), dtype=np.float32)
    if box is not None:
        x1, y1, x2, y2 = [int(np.clip(round(v), 0, image_size - 1)) for v in box]
        box_map[y1 : y2 + 1, x1 : x2 + 1] = 1.0

    return np.stack([pos_map, neg_map, box_map], axis=0)


def _generate_multi_object_prompt_sample(
    image_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate a 64x64 RGB scene with 2 distinct objects (Obj A and Obj B) for prompt disambiguation."""
    img = np.full((image_size, image_size, 3), 28, dtype=np.float32)
    img += rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    ax = int(rng.integers(14, 24))
    ay = int(rng.integers(16, 48))
    ar = int(rng.integers(8, 12))
    bx = int(rng.integers(40, 50))
    by = int(rng.integers(16, 48))
    br = int(rng.integers(8, 12))

    mask_a = np.zeros((image_size, image_size), dtype=np.uint8)
    mask_b = np.zeros((image_size, image_size), dtype=np.uint8)
    cv2.circle(mask_a, (ax, ay), ar, 1, thickness=-1)
    cv2.rectangle(mask_b, (bx - br, by - br), (bx + br, by + br), 1, thickness=-1)

    cv2.circle(img, (ax, ay), ar, (220, 82, 72), thickness=-1)
    cv2.rectangle(img, (bx - br, by - br), (bx + br, by + br), (64, 152, 232), thickness=-1)

    objects = [
        {
            "name": "target_A",
            "center": (float(ax), float(ay)),
            "box": (float(ax - ar), float(ay - ar), float(ax + ar), float(ay + ar)),
            "mask": mask_a.astype(np.float32),
        },
        {
            "name": "target_B",
            "center": (float(bx), float(by)),
            "box": (float(bx - br), float(by - br), float(bx + br), float(by + br)),
            "mask": mask_b.astype(np.float32),
        },
    ]
    return img, objects


def run_promptable_mask_decoder_lab(cfg: OpenVocabSAM2Config) -> dict[str, Any]:
    """Train & verify the SAM-style Promptable Multi-Mask Decoder on multi-object scenes."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 77)

    imgs_t: list[np.ndarray] = []
    prompts_t: list[np.ndarray] = []
    masks_t: list[np.ndarray] = []
    for _ in range(cfg.sam_train_scenes):
        scene, objs = _generate_multi_object_prompt_sample(cfg.sam_image_size, rng)
        for idx_o, obj in enumerate(objs):
            other = objs[1 - idx_o]
            pmap = build_prompt_maps(
                cfg.sam_image_size,
                pos_point=obj["center"],
                neg_point=other["center"],
                box=obj["box"],
            )
            imgs_t.append(scene)
            prompts_t.append(pmap)
            masks_t.append(obj["mask"])

    x_img = torch.from_numpy(np.stack(imgs_t)).permute(0, 3, 1, 2).float() / 255.0
    x_pm = torch.from_numpy(np.stack(prompts_t)).float()
    y_m = torch.from_numpy(np.stack(masks_t)).float()

    decoder = CompactPromptableMaskDecoder(embed_dim=16, num_multimasks=3)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=1.4e-2)

    for _ in range(cfg.sam_epochs):
        decoder.train()
        optimizer.zero_grad()
        logits, pred_ious = decoder(x_img, x_pm)

        y_exp = y_m.unsqueeze(1).expand_as(logits)
        bce_per_mask = F.binary_cross_entropy_with_logits(logits, y_exp, reduction="none").mean(dim=(2, 3))
        probs = torch.sigmoid(logits)
        inter = (probs * y_exp).sum(dim=(2, 3))
        union = (probs + y_exp - probs * y_exp).sum(dim=(2, 3)).clamp(min=1.0)
        actual_ious = inter / union
        dice_loss = 1.0 - (2.0 * inter + 1.0) / ((probs + y_exp).sum(dim=(2, 3)) + 1.0)

        best_mask_loss = (bce_per_mask + dice_loss).min(dim=1).values.mean()
        iou_head_loss = F.mse_loss(pred_ious, actual_ious.detach())
        (best_mask_loss + 0.5 * iou_head_loss).backward()
        optimizer.step()

    eval_scene, eval_objs = _generate_multi_object_prompt_sample(cfg.sam_image_size, rng)
    eval_x = torch.from_numpy(eval_scene).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    decoder.eval()
    prompt_eval: dict[str, Any] = {}
    with torch.no_grad():
        for idx_o, obj in enumerate(eval_objs):
            other = eval_objs[1 - idx_o]
            pmap = build_prompt_maps(
                cfg.sam_image_size,
                pos_point=obj["center"],
                neg_point=other["center"],
                box=obj["box"],
            )
            pm_t = torch.from_numpy(pmap).unsqueeze(0).float()
            m_logits, p_ious = decoder(eval_x, pm_t)
            best_k = int(torch.argmax(p_ious[0]).item())
            pred_bin = (torch.sigmoid(m_logits[0, best_k]) >= 0.5).cpu().numpy().astype(np.float32)

            gt_m = obj["mask"]
            other_m = other["mask"]
            target_iou = float((pred_bin * gt_m).sum() / max((pred_bin + gt_m - pred_bin * gt_m).sum(), 1.0))
            leakage_on_other = float((pred_bin * other_m).sum() / max(other_m.sum(), 1.0))

            prompt_eval[obj["name"]] = {
                "pos_point": obj["center"],
                "neg_point": other["center"],
                "box": obj["box"],
                "pred_ious": [round(float(v), 4) for v in p_ious[0].tolist()],
                "selected_mask_index": best_k,
                "target_iou": round(target_iou, 4),
                "leakage_on_other": round(leakage_on_other, 4),
                "pred_mask": pred_bin,
                "gt_mask": gt_m,
            }

    return {
        "eval_scene_rgb": eval_scene,
        "target_A": prompt_eval["target_A"],
        "target_B": prompt_eval["target_B"],
    }


# ---------------------------------------------------------------------------
# 3. SAM 2 Streaming Memory-Bank Cross-Attention Video Propagator
# ---------------------------------------------------------------------------
class CompactSAM2MemoryTracker(nn.Module):
    """Compact SAM 2 pattern: visual encoder + memory encoder + MultiheadAttention memory bank -> mask."""

    def __init__(self, embed_dim: int = 16, num_heads: int = 4) -> None:
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),         # 64 -> 32
            nn.ReLU(inplace=True),
            nn.Conv2d(12, embed_dim, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(inplace=True),
        )
        self.memory_encoder = nn.Sequential(
            nn.Conv2d(embed_dim + 1, embed_dim, kernel_size=3, stride=2, padding=1),  # 16 -> 8 (64 tokens!)
            nn.ReLU(inplace=True),
        )
        self.memory_key_pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 16 -> 8
        self.memory_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        # Lightweight decoder fusing current features, cross-attended memory, and appearance affinity at full 64x64
        self.mask_decoder = nn.Sequential(
            nn.Conv2d(embed_dim * 2, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2),  # 16 -> 32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(8, 8, kernel_size=2, stride=2),   # 32 -> 64
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Conv2d(9, 1, kernel_size=3, padding=1)

    def encode_frame(self, frame_t: torch.Tensor) -> torch.Tensor:
        return self.frame_encoder(frame_t)  # (1, D, 16, 16)

    def encode_memory_entry(
        self,
        feat_16: torch.Tensor,
        frame_64: torch.Tensor,
        mask_64: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (frame_feat, mask) into 8x8 memory keys/values and masked RGB appearance prototype."""
        mask_16 = F.interpolate(mask_64, size=feat_16.shape[-2:], mode="area")
        k_8 = self.memory_key_pool(feat_16)
        v_8 = self.memory_encoder(torch.cat([feat_16, mask_16], dim=1))
        k_tok = k_8.flatten(2).transpose(1, 2)  # (1, 64, D)
        v_tok = v_8.flatten(2).transpose(1, 2)  # (1, 64, D)
        m_flat = mask_64.flatten(2)
        proto_rgb = (frame_64.flatten(2) * m_flat).sum(dim=2) / m_flat.sum(dim=2).clamp(min=1.0)  # (1, 3)
        return k_tok, v_tok, proto_rgb

    def propagate_step(
        self,
        curr_feat_16: torch.Tensor,
        curr_frame_64: torch.Tensor,
        memory_bank: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Cross-attend 16x16 query tokens against FIFO 8x8 memory bank and decode full-resolution mask."""
        b, d, h, w = curr_feat_16.shape
        q_tok = curr_feat_16.flatten(2).transpose(1, 2)  # (1, 256, D)
        k_all = torch.cat([m[0] for m in memory_bank], dim=1)  # (1, M*64, D)
        v_all = torch.cat([m[1] for m in memory_bank], dim=1)  # (1, M*64, D)
        attn_out, _ = self.memory_attn(q_tok, k_all, v_all, need_weights=False)
        attn_map = attn_out.transpose(1, 2).reshape(b, d, h, w)
        dec_64 = self.mask_decoder(torch.cat([curr_feat_16, attn_map], dim=1))

        # High-resolution appearance affinity map against remembered object prototypes
        mean_proto = torch.stack([m[2] for m in memory_bank], dim=0).mean(dim=0)  # (1, 3)
        affinity_64 = torch.exp(
            -6.0 * ((curr_frame_64 - mean_proto.unsqueeze(-1).unsqueeze(-1)) ** 2).sum(dim=1, keepdim=True)
        )
        return self.refine(torch.cat([dec_64, affinity_64], dim=1))


def _generate_moving_video_sequence(
    num_frames: int = 8,
    image_size: int = 64,
    seed: int = 42,
    occlude_frame: int = 4,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate an 8-frame RGB video with moving target, moving distractor, and brief Frame-4 occlusion."""
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []
    gt_masks: list[np.ndarray] = []

    for t in range(num_frames):
        frame = np.full((image_size, image_size, 3), 26, dtype=np.float32)
        frame += rng.normal(0.0, 3.5, size=frame.shape).astype(np.float32)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        tx = int(12 + t * 5.6)
        ty = int(28 + 6.0 * np.sin(t * 0.7))
        rad = 8

        dx = int(52 - t * 4.5)
        dy = 48
        cv2.rectangle(frame, (dx - 7, dy - 7), (dx + 7, dy + 7), (52, 130, 224), thickness=-1)

        mask = np.zeros((image_size, image_size), dtype=np.uint8)
        cv2.circle(mask, (tx, ty), rad, 1, thickness=-1)
        cv2.circle(frame, (tx, ty), rad, (232, 86, 54), thickness=-1)

        if t == occlude_frame:
            cv2.rectangle(frame, (tx - 3, 6), (tx + 5, image_size - 6), (78, 86, 98), thickness=-1)
            mask[:, max(0, tx - 3) : min(image_size, tx + 6)] = 0

        frames.append(frame)
        gt_masks.append(mask.astype(np.float32))

    return frames, gt_masks


def run_sam2_video_propagation_lab(cfg: OpenVocabSAM2Config) -> dict[str, Any]:
    """Train & run SAM 2 streaming memory-bank propagation from a single Frame-0 user mask prompt."""
    torch.manual_seed(cfg.seed + 11)
    tracker = CompactSAM2MemoryTracker(embed_dim=16, num_heads=4)
    optimizer = torch.optim.Adam(tracker.parameters(), lr=1.5e-2)

    train_clips = [
        _generate_moving_video_sequence(
            num_frames=5, image_size=cfg.sam_image_size, seed=cfg.seed + 200 + i, occlude_frame=3
        )
        for i in range(2)
    ]
    pos_weight = torch.tensor([6.0])

    for _epoch in range(cfg.video_train_epochs):
        tracker.train()
        for frames_c, masks_c in train_clips:
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0)
            f0 = torch.from_numpy(frames_c[0]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            m0 = torch.from_numpy(masks_c[0]).unsqueeze(0).unsqueeze(0).float()
            mem_bank: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [
                tracker.encode_memory_entry(tracker.encode_frame(f0), f0, m0)
            ]
            for t in range(1, len(frames_c)):
                ft = torch.from_numpy(frames_c[t]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                gt_t = torch.from_numpy(masks_c[t]).unsqueeze(0).unsqueeze(0).float()
                curr_feat = tracker.encode_frame(ft)
                logits_t = tracker.propagate_step(curr_feat, ft, mem_bank)
                probs_t = torch.sigmoid(logits_t)
                inter = (probs_t * gt_t).sum()
                dice_l = 1.0 - (2.0 * inter + 1.0) / (probs_t.sum() + gt_t.sum() + 1.0)
                bce_l = F.binary_cross_entropy_with_logits(logits_t, gt_t, pos_weight=pos_weight)
                total_loss = total_loss + bce_l + 1.5 * dice_l
                with torch.no_grad():
                    if float(gt_t.sum().item()) > 120.0:
                        entry = tracker.encode_memory_entry(curr_feat.detach(), ft, gt_t)
                        mem_bank.append(entry)
                        if len(mem_bank) > cfg.memory_bank_size:
                            mem_bank = [mem_bank[0], *mem_bank[-(cfg.memory_bank_size - 1) :]]
            (total_loss / (len(frames_c) - 1)).backward()
            optimizer.step()

    eval_frames, eval_gts = _generate_moving_video_sequence(
        num_frames=cfg.video_frames,
        image_size=cfg.sam_image_size,
        seed=cfg.seed + 999,
        occlude_frame=4,
    )

    tracker.eval()
    pred_masks: list[np.ndarray] = [eval_gts[0].copy()]
    sam2_ious: list[float] = [1.0]
    static_ious: list[float] = [1.0]

    with torch.no_grad():
        f0 = torch.from_numpy(eval_frames[0]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        m0 = torch.from_numpy(eval_gts[0]).unsqueeze(0).unsqueeze(0).float()
        mem_bank = [tracker.encode_memory_entry(tracker.encode_frame(f0), f0, m0)]
        memory_updates = 1

        for t in range(1, cfg.video_frames):
            ft = torch.from_numpy(eval_frames[t]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            curr_feat = tracker.encode_frame(ft)
            logits_t = tracker.propagate_step(curr_feat, ft, mem_bank)
            probs_t = torch.sigmoid(logits_t)
            pred_bin = (probs_t[0, 0] >= 0.5).cpu().numpy().astype(np.float32)
            pred_masks.append(pred_bin)

            gt_m = eval_gts[t]
            inter = float((pred_bin * gt_m).sum())
            union = float((pred_bin + gt_m - pred_bin * gt_m).sum())
            sam2_ious.append(round(inter / max(union, 1.0), 4))

            st_inter = float((eval_gts[0] * gt_m).sum())
            st_union = float((eval_gts[0] + gt_m - eval_gts[0] * gt_m).sum())
            static_ious.append(round(st_inter / max(st_union, 1.0), 4))

            pred_area = float(pred_bin.sum())
            if float(probs_t.max().item()) > 0.75 and pred_area >= 120.0:
                entry = tracker.encode_memory_entry(
                    curr_feat, ft, torch.from_numpy(pred_bin).unsqueeze(0).unsqueeze(0)
                )
                mem_bank.append(entry)
                memory_updates += 1
                if len(mem_bank) > cfg.memory_bank_size:
                    mem_bank = [mem_bank[0], *mem_bank[-(cfg.memory_bank_size - 1) :]]

    return {
        "frames": eval_frames,
        "gt_masks": eval_gts,
        "pred_masks": pred_masks,
        "occlude_frame": 4,
        "sam2_frame_ious": sam2_ious,
        "static_baseline_ious": static_ious,
        "sam2_mean_iou": round(float(np.mean(sam2_ious)), 4),
        "static_mean_iou": round(float(np.mean(static_ious)), 4),
        "post_occlusion_iou": round(float(np.mean(sam2_ious[5:])), 4),
        "memory_bank_capacity": cfg.memory_bank_size,
        "memory_updates_accepted": memory_updates,
    }


def run_open_vocab_sam2_lab(config: OpenVocabSAM2Config | None = None) -> dict[str, Any]:
    """Run the complete Track 06 / Station 07b Open-Vocabulary Detection & SAM 2 laboratory."""
    cfg = config or OpenVocabSAM2Config()
    open_vocab = train_clip_vs_siglip_open_vocab(cfg)
    promptable = run_promptable_mask_decoder_lab(cfg)
    video_prop = run_sam2_video_propagation_lab(cfg)
    return {
        "open_vocab": open_vocab,
        "promptable_sam": promptable,
        "sam2_video": video_prop,
    }


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    vis = rgb.astype(np.float32).copy()
    m = mask > 0.5
    vis[m] = 0.45 * vis[m] + 0.55 * np.array(color, dtype=np.float32)
    return np.clip(vis, 0, 255).astype(np.uint8)


def plot_open_vocab_sam2_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic grid: (1) SigLIP Zero-Shot Grounding, (2) Promptable Mask Decoder, (3) SAM 2 Video."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), dpi=130)

    # Panel 1: Zero-Shot Open-Vocabulary Grounding (including UNSEEN novel prompt compositions)
    ax1 = axes[0]
    ov = report["open_vocab"]
    ax1.imshow(ov["grounding_scene_rgb"])
    for det in ov["grounded_detections"]:
        x1, y1, x2, y2 = det["box"]
        is_novel = det["is_unseen_novel"]
        col = "#FFD600" if is_novel else "#00E676"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.2, edgecolor=col, facecolor="none")
        ax1.add_patch(rect)
        tag = f"{det['prompt']} ({det['score']:.2f})" + (" [NOVEL]" if is_novel else "")
        ax1.text(
            x1,
            max(4, y1 - 3),
            tag,
            color="#111111" if is_novel else "#0B2E26",
            fontsize=7.3,
            fontweight="bold",
            bbox={"facecolor": col, "alpha": 0.9, "pad": 1.1, "edgecolor": "none"},
        )
    ax1.set_title(
        f"1) SigLIP Open-Vocab Grounding (Unseen Top-1={ov['siglip_sigmoid']['unseen_novel_top1_acc']:.2f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.axis("off")

    # Panel 2: Promptable Mask Decoder (Prompt A vs Prompt B side-by-side)
    ax2 = axes[1]
    ps = report["promptable_sam"]
    scene = ps["eval_scene_rgb"]
    ov_a = _overlay_mask(scene, ps["target_A"]["pred_mask"], (50, 230, 120))
    ov_b = _overlay_mask(scene, ps["target_B"]["pred_mask"], (80, 190, 255))
    sep = np.full((scene.shape[0], 4, 3), 255, dtype=np.uint8)
    ax2.imshow(np.concatenate([ov_a, sep, ov_b], axis=1))
    for offset_x, key in [(0, "target_A"), (scene.shape[1] + 4, "target_B")]:
        px, py = ps[key]["pos_point"]
        nx, ny = ps[key]["neg_point"]
        ax2.scatter([px + offset_x], [py], marker="+", s=85, c="#00FF66", lw=2.2)
        ax2.scatter([nx + offset_x], [ny], marker="x", s=65, c="#FF3D00", lw=2.0)
    ax2.set_title(
        f"2) Promptable Decoder: IoU A={ps['target_A']['target_iou']:.2f} | B={ps['target_B']['target_iou']:.2f}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax2.axis("off")

    # Panel 3: SAM 2 Streaming Memory-Attention Propagation IoU Curve
    ax3 = axes[2]
    vid = report["sam2_video"]
    t_axis = np.arange(len(vid["sam2_frame_ious"]))
    ax3.plot(
        t_axis,
        vid["sam2_frame_ious"],
        color="#1565C0",
        marker="o",
        lw=2.4,
        label=f"SAM 2 Memory Attn (mean={vid['sam2_mean_iou']:.2f})",
    )
    ax3.plot(
        t_axis,
        vid["static_baseline_ious"],
        color="#C62828",
        marker="s",
        lw=2.0,
        ls="--",
        label=f"Static Frame-0 Copy (mean={vid['static_mean_iou']:.2f})",
    )
    ax3.axvline(vid["occlude_frame"], color="#F57C00", ls=":", lw=1.8, label="Frame 4 Partial Occlusion")
    ax3.set_title("3) SAM 2 Streaming Memory Propagation (Frame-0 Prompt Only)", fontsize=9.8, fontweight="bold")
    ax3.set_xlabel("Video Frame Index (t)")
    ax3.set_ylabel("Mask IoU Retention")
    ax3.set_ylim(-0.04, 1.08)
    ax3.set_xticks(t_axis)
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower left", fontsize=7.6)

    fig.tight_layout()
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 07b Open-Vocabulary Detection & SAM 2 lab."""
    parser = argparse.ArgumentParser(description="Track 06 / Station 07b Open-Vocab & SAM 2 Diagnostics")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--fast", action="store_true", help="Fast smoke-mode epochs for quick CLI export")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for 3-panel plot")
    args = parser.parse_args(argv)

    cfg = OpenVocabSAM2Config(
        seed=args.seed,
        dual_encoder_epochs=1 if args.fast else 64,
        sam_train_scenes=2 if args.fast else 6,
        sam_epochs=1 if args.fast else 16,
        video_train_epochs=1 if args.fast else 8,
    )
    report = run_open_vocab_sam2_lab(cfg)

    ov = report["open_vocab"]
    ps = report["promptable_sam"]
    vid = report["sam2_video"]

    print(
        f"Dual-Encoder (Offline HF CLIPTextModel + ConvNet): "
        f"CLIP InfoNCE seen={ov['clip_infonce']['seen_top1_acc']:.3f} unseen={ov['clip_infonce']['unseen_novel_top1_acc']:.3f} | "
        f"SigLIP Sigmoid seen={ov['siglip_sigmoid']['seen_top1_acc']:.3f} unseen={ov['siglip_sigmoid']['unseen_novel_top1_acc']:.3f}"
    )
    print(f"Open-Vocab Novel Grounding IoUs (batched_nms): {ov['novel_prompt_grounding_ious']}")
    print(
        f"Promptable Mask Decoder (3 masks + IoU head): "
        f"Target A IoU={ps['target_A']['target_iou']:.4f} (leak={ps['target_A']['leakage_on_other']:.3f}) | "
        f"Target B IoU={ps['target_B']['target_iou']:.4f} (leak={ps['target_B']['leakage_on_other']:.3f})"
    )
    print(
        f"SAM 2 Streaming Memory Propagation (8 frames, F4 occlusion): "
        f"SAM2 mean_IoU={vid['sam2_mean_iou']:.4f} | post_occlusion={vid['post_occlusion_iou']:.4f} | "
        f"static_baseline={vid['static_mean_iou']:.4f}"
    )

    if args.out:
        fig = plot_open_vocab_sam2_diagnostics(report, out_path=args.out)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
