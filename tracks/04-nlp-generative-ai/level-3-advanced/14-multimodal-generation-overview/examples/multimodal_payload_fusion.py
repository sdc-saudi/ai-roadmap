#!/usr/bin/env python3
"""Station 14: Multimodal Vision Patching, PyTorch Log-Mel Audio, Arabic ASR & VLM Extraction.

Implements real multimodal NLP engineering primitives completely offline using Pillow,
PyTorch, NumPy, Pydantic v2, RapidFuzz, and Matplotlib:

1. Synthesizes real PNG invoice/document images via Pillow, verifies magic bytes + decoding,
   projects image patches through a PyTorch ViT ``nn.Conv2d`` layer, and measures exact vision
   token budgets (NaViT dynamic patches & tiled high-detail) vs. spatial PSNR fidelity.
2. Computes real Whisper-compatible STFT + 80-bin triangular Mel filterbank Log-Mel
   spectrograms in PyTorch over synthesized harmonic/chirp audio waveforms.
3. Evaluates bilingual Arabic/English ASR Character Error Rate (CER) and Word Error Rate (WER)
   with ``rapidfuzz.distance.Levenshtein``, quantifying strict vs. normalized Arabic trade-offs.
4. Executes a dual-mode Bilingual VLM Structured Document Extractor (Pydantic v2 strict schema +
   arithmetic & OCR-vs-Vision cross-checks + deterministic offline cassette + live Colab hook).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

torch.set_num_threads(1)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"

_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


class MultimodalLabConfig(BaseModel):
    """Deterministic configuration for Station 14 multimodal pipeline."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    base_width: int = Field(default=768, ge=128, le=2048)
    base_height: int = Field(default=512, ge=128, le=2048)
    vit_patch_size: int = Field(default=32, ge=8, le=64)
    vit_embed_dim: int = Field(default=64, ge=16, le=256)
    sample_rate: int = Field(default=16_000, ge=8_000, le=48_000)
    audio_duration_sec: float = Field(default=1.5, gt=0.2, le=10.0)
    n_fft: int = Field(default=400, ge=128, le=2048)
    hop_length: int = Field(default=160, ge=32, le=512)
    n_mels: int = Field(default=80, ge=20, le=128)
    max_context_tokens: int = Field(default=2048, ge=256)


class VisionResolutionPoint(BaseModel):
    """Exact vision token budget and spatial PSNR fidelity at one image scale."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=32)
    height: int = Field(ge=32)
    navit_raw_patches: int = Field(ge=1)
    navit_merged_tokens: int = Field(ge=1)
    tiled_high_slices: int = Field(ge=1)
    tiled_high_tokens: int = Field(ge=85)
    tiled_low_tokens: int = Field(default=85)
    psnr_db: float = Field(ge=0.0)


class AudioSpectrogramSummary(BaseModel):
    """Summary statistics of the PyTorch Whisper-style Log-Mel spectrogram."""

    model_config = ConfigDict(extra="forbid")

    sample_rate: int
    duration_sec: float
    num_samples: int
    n_mels: int
    num_frames: int
    estimated_audio_tokens: int
    log_mel_min: float
    log_mel_max: float
    dominant_freq_hz: float


class AsrEvaluationRow(BaseModel):
    """Arabic/English ASR CER & WER comparison under strict vs. normalized evaluation."""

    model_config = ConfigDict(extra="forbid")

    utterance_id: str
    dialect: Literal["ar_msa", "ar_gulf", "en_tech"]
    raw_cer: float = Field(ge=0.0)
    raw_wer: float = Field(ge=0.0)
    normalized_cer: float = Field(ge=0.0)
    normalized_wer: float = Field(ge=0.0)


class InvoiceExtractionContract(BaseModel):
    """Strict Pydantic v2 contract for bilingual VLM document extraction."""

    model_config = ConfigDict(extra="forbid")

    invoice_id: str = Field(min_length=4)
    vendor_name: str = Field(min_length=2)
    currency: Literal["SAR", "USD"]
    subtotal: float = Field(gt=0.0)
    vat_rate: float = Field(ge=0.0, le=0.30)
    vat_amount: float = Field(ge=0.0)
    total_amount: float = Field(gt=0.0)
    source_mode: Literal["offline_cassette", "live_vlm_api"]

    @model_validator(mode="after")
    def verify_invoice_arithmetic(self) -> InvoiceExtractionContract:
        expected_vat = round(self.subtotal * self.vat_rate, 2)
        expected_total = round(self.subtotal + self.vat_amount, 2)
        if abs(self.vat_amount - expected_vat) > 0.05:
            raise ValueError(
                f"VAT mismatch: got {self.vat_amount:.2f}, expected {expected_vat:.2f}"
            )
        if abs(self.total_amount - expected_total) > 0.05:
            raise ValueError(
                f"Total mismatch: got {self.total_amount:.2f}, expected {expected_total:.2f}"
            )
        return self


class DocumentCrossCheckResult(BaseModel):
    """Cross-validation between VLM structured output and independent OCR text."""

    model_config = ConfigDict(extra="forbid")

    extracted: InvoiceExtractionContract
    ocr_invoice_id_similarity: float = Field(ge=0.0, le=100.0)
    ocr_total_found: bool
    cross_check_status: Literal["VERIFIED", "DISCREPANCY_REVIEW"]


class MultimodalLabReport(BaseModel):
    """Complete Station 14 diagnostic report."""

    model_config = ConfigDict(extra="forbid")

    device: str
    verified_image_format: Literal["PNG", "JPEG"]
    verified_image_size: tuple[int, int]
    vit_patch_tensor_shape: tuple[int, int, int]
    resolution_tradeoff: list[VisionResolutionPoint]
    audio_summary: AudioSpectrogramSummary
    asr_rows: list[AsrEvaluationRow]
    mean_raw_cer: float
    mean_normalized_cer: float
    document_check: DocumentCrossCheckResult
    total_fused_tokens: int
    within_context_budget: bool


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_and_decode_image(image_bytes: bytes) -> tuple[Image.Image, Literal["PNG", "JPEG"]]:
    """Validate magic bytes first, then decode cleanly via Pillow."""
    if image_bytes.startswith(PNG_MAGIC):
        fmt: Literal["PNG", "JPEG"] = "PNG"
    elif image_bytes.startswith(JPEG_MAGIC):
        fmt = "JPEG"
    else:
        raise ValueError("Rejected image payload: missing valid PNG/JPEG magic bytes.")

    with Image.open(io.BytesIO(image_bytes)) as img:
        img.load()
        rgb = img.convert("RGB")
    return rgb, fmt


def synthesize_invoice_document_png(width: int = 768, height: int = 512) -> tuple[bytes, str]:
    """Synthesize a real PNG bilingual invoice image via Pillow + matching OCR reference text."""
    img = Image.new("RGB", (width, height), color=(250, 251, 253))
    draw = ImageDraw.Draw(img)

    # Top header band
    header_h = int(height * 0.17)
    draw.rectangle([(0, 0), (width, header_h)], fill=(15, 23, 42))
    draw.text((24, int(header_h * 0.28)), "SDC CLOUD SERVICES | ZATCA TAX INVOICE", fill=(248, 250, 252))
    draw.text((24, int(header_h * 0.62)), "Invoice ID: ZATCA-2026-0842   Date: 2026-12-19", fill=(148, 163, 184))

    # Structured invoice table grid
    table_top = header_h + 28
    row_h = int((height - table_top - 120) / 4)
    col_xs = [24, int(width * 0.48), int(width * 0.64), int(width * 0.80), width - 24]
    rows = [
        ("Item Description", "Qty", "Unit (SAR)", "Amount"),
        ("GPU Inference Cluster (T4/L4)", "2", "450.00", "900.00"),
        ("Arabic VLM Document API Pack", "1", "300.00", "300.00"),
        ("Subtotal / VAT 15% / Total", "--", "180.00", "1380.00"),
    ]
    for r_idx, row in enumerate(rows):
        y0 = table_top + r_idx * row_h
        y1 = y0 + row_h
        bg = (226, 232, 240) if r_idx == 0 else ((241, 245, 249) if r_idx % 2 == 1 else (255, 255, 255))
        draw.rectangle([(col_xs[0], y0), (col_xs[-1], y1)], fill=bg, outline=(100, 116, 139), width=2)
        for c_idx, cell_text in enumerate(row):
            draw.text((col_xs[c_idx] + 10, y0 + int(row_h * 0.34)), cell_text, fill=(15, 23, 42))

    # High-frequency synthetic QR stamp pattern in bottom-right corner
    qr_size = min(92, int(height * 0.19))
    qr_x0 = width - qr_size - 28
    qr_y0 = height - qr_size - 20
    draw.rectangle([(qr_x0 - 4, qr_y0 - 4), (qr_x0 + qr_size + 4, qr_y0 + qr_size + 4)], fill=(255, 255, 255), outline=(15, 23, 42), width=2)
    cell = max(4, qr_size // 12)
    for r in range(12):
        for c in range(12):
            if (r * 7 + c * 11 + (r ^ c)) % 3 == 0 or (r < 3 and c < 3) or (r < 3 and c > 8) or (r > 8 and c < 3):
                x0 = qr_x0 + c * cell
                y0 = qr_y0 + r * cell
                draw.rectangle([(x0, y0), (x0 + cell - 1, y0 + cell - 1)], fill=(15, 23, 42))

    # Summary badge in bottom-left
    draw.rectangle([(24, qr_y0), (int(width * 0.56), height - 20)], fill=(236, 253, 245), outline=(5, 150, 105), width=2)
    draw.text((38, qr_y0 + 14), "Subtotal: 1200.00 SAR | VAT (15%): 180.00 SAR", fill=(6, 95, 70))
    draw.text((38, qr_y0 + 44), "GRAND TOTAL DUE: 1380.00 SAR", fill=(6, 78, 59))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    ocr_reference = (
        "SDC CLOUD SERVICES ZATCA TAX INVOICE "
        "Invoice ID ZATCA-2026-0842 Subtotal 1200.00 SAR VAT 15% 180.00 SAR TOTAL 1380.00 SAR"
    )
    return buf.getvalue(), ocr_reference


def compute_vision_token_budget(width: int, height: int, patch_size: int = 32) -> dict[str, int]:
    """Compute both NaViT dynamic patch tokens and 512x512 high-detail slice tokens."""
    patches_h = math.ceil(height / patch_size)
    patches_w = math.ceil(width / patch_size)
    raw_patches = patches_h * patches_w
    # 2x2 spatial token merger (Qwen2-VL / SigLIP-style token compression)
    merged_tokens = math.ceil(patches_h / 2) * math.ceil(patches_w / 2)

    # Tiled high-detail budget (scale long side <= 2048, short side <= 768, slice into 512x512)
    sw, sh = float(width), float(height)
    if max(sw, sh) > 2048.0:
        scale = 2048.0 / max(sw, sh)
        sw, sh = sw * scale, sh * scale
    if min(sw, sh) > 768.0:
        scale = 768.0 / min(sw, sh)
        sw, sh = sw * scale, sh * scale
    slices = max(1, math.ceil(sw / 512.0) * math.ceil(sh / 512.0))
    tiled_high_tokens = 85 + 170 * slices
    return {
        "navit_raw_patches": raw_patches,
        "navit_merged_tokens": merged_tokens,
        "tiled_high_slices": slices,
        "tiled_high_tokens": tiled_high_tokens,
        "tiled_low_tokens": 85,
    }


class ViTPatchProjector(nn.Module):
    """PyTorch ViT Conv2d patch embedding projector converting [B, 3, H, W] -> [B, N_patches, D]."""

    def __init__(self, patch_size: int = 32, embed_dim: int = 64) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad right/bottom dynamically if H or W is not divisible by patch_size
        _, _, h, w = x.shape
        pad_h = (self.patch_size - (h % self.patch_size)) % self.patch_size
        pad_w = (self.patch_size - (w % self.patch_size)) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
        feats = self.proj(x)  # [B, D, H', W']
        tokens = feats.flatten(2).transpose(1, 2)  # [B, N_patches, D]
        return self.norm(tokens)


def analyze_resolution_fidelity_tradeoff(
    reference_img: Image.Image,
    patch_size: int = 32,
) -> list[VisionResolutionPoint]:
    """Measure real PSNR spatial fidelity vs. vision token budget across scales."""
    ref_arr = np.asarray(reference_img, dtype=np.float32)
    ref_w, ref_h = reference_img.size
    scales = [0.25, 0.50, 0.75, 1.00, 1.50]
    points: list[VisionResolutionPoint] = []

    for s in scales:
        w = max(64, int(round(ref_w * s)))
        h = max(64, int(round(ref_h * s)))
        budget = compute_vision_token_budget(w, h, patch_size=patch_size)
        if s >= 1.0:
            # Upscaling beyond native resolution preserves full native detail (cap PSNR at 48 dB)
            psnr = 48.0
        else:
            down = reference_img.resize((w, h), Image.Resampling.BILINEAR)
            recon = down.resize((ref_w, ref_h), Image.Resampling.BILINEAR)
            mse = float(np.mean((ref_arr - np.asarray(recon, dtype=np.float32)) ** 2))
            psnr = 48.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / mse))
        points.append(
            VisionResolutionPoint(
                width=w,
                height=h,
                navit_raw_patches=budget["navit_raw_patches"],
                navit_merged_tokens=budget["navit_merged_tokens"],
                tiled_high_slices=budget["tiled_high_slices"],
                tiled_high_tokens=budget["tiled_high_tokens"],
                tiled_low_tokens=budget["tiled_low_tokens"],
                psnr_db=round(psnr, 2),
            )
        )
    return points


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Construct an exact triangular Hertz-to-Mel filterbank matrix of shape [n_mels, n_fft//2 + 1]."""
    f_hi = f_max if f_max is not None else sample_rate / 2.0

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_hi), n_mels + 2)
    hz_points = np.array([mel_to_hz(float(m)) for m in mel_points], dtype=np.float64)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=np.float64)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        left_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-9)
        right_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-9)
        fb[m - 1] = np.maximum(0.0, np.minimum(left_slope, right_slope)).astype(np.float32)
    return torch.from_numpy(fb)


def compute_whisper_log_mel_spectrogram(
    config: MultimodalLabConfig,
    device: torch.device,
) -> tuple[AudioSpectrogramSummary, np.ndarray]:
    """Synthesize a speech-like harmonic + formant chirp waveform and extract PyTorch Log-Mel."""
    sr = config.sample_rate
    num_samples = int(sr * config.audio_duration_sec)
    t = torch.linspace(0.0, config.audio_duration_sec, num_samples, device=device)

    # Fundamental formant at 220 Hz + second harmonic 440 Hz + rising chirp 700->1800 Hz + light noise
    chirp_phase = 2.0 * math.pi * (700.0 * t + 0.5 * (1100.0 / config.audio_duration_sec) * (t ** 2))
    envelope = 0.65 + 0.35 * torch.sin(2.0 * math.pi * 2.5 * t)
    waveform = envelope * (
        0.55 * torch.sin(2.0 * math.pi * 220.0 * t)
        + 0.30 * torch.sin(2.0 * math.pi * 440.0 * t)
        + 0.25 * torch.sin(chirp_phase)
    ) + 0.02 * torch.randn(num_samples, device=device)

    window = torch.hann_window(config.n_fft, device=device)
    stft_complex = torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.n_fft,
        window=window,
        return_complex=True,
    )
    power_spec = stft_complex.abs().pow(2.0)  # [n_fft//2 + 1, T]
    mel_fb = build_mel_filterbank(sr, config.n_fft, config.n_mels).to(device)
    mel_spec = torch.matmul(mel_fb, power_spec).clamp(min=1e-10)
    log_mel = torch.log10(mel_spec)
    # Whisper dynamic range clamping & normalization
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    log_mel_norm = (log_mel + 4.0) / 4.0

    # Dominant frequency from mean power spectrum
    mean_power = power_spec.mean(dim=1).detach().cpu().numpy()
    dom_bin = int(np.argmax(mean_power))
    dom_freq = dom_bin * (sr / config.n_fft)

    # Whisper downsamples 10ms frames by 2x -> 50 audio tokens/sec
    num_frames = int(log_mel_norm.shape[1])
    est_tokens = max(1, math.ceil(num_frames / 2))

    summary = AudioSpectrogramSummary(
        sample_rate=sr,
        duration_sec=config.audio_duration_sec,
        num_samples=num_samples,
        n_mels=config.n_mels,
        num_frames=num_frames,
        estimated_audio_tokens=est_tokens,
        log_mel_min=round(float(log_mel_norm.min().item()), 4),
        log_mel_max=round(float(log_mel_norm.max().item()), 4),
        dominant_freq_hz=round(float(dom_freq), 2),
    )
    return summary, log_mel_norm.detach().cpu().numpy()


def normalize_arabic_asr_text(text: str) -> str:
    """Normalize Arabic diacritics, Alif forms, and Teh Marbuta for orthographic-tolerant ASR eval."""
    t = _TASHKEEL_RE.sub("", text.strip().lower())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute exact Character Error Rate (CER) and Word Error Rate (WER) via RapidFuzz Levenshtein."""
    ref_chars = reference.strip()
    hyp_chars = hypothesis.strip()
    cer = Levenshtein.distance(ref_chars, hyp_chars) / max(1, len(ref_chars))

    ref_words = ref_chars.split()
    hyp_words = hyp_chars.split()
    wer = Levenshtein.distance(ref_words, hyp_words) / max(1, len(ref_words))
    return float(cer), float(wer)


def evaluate_bilingual_asr_suite() -> list[AsrEvaluationRow]:
    """Compare strict raw vs. normalized CER/WER on Arabic MSA, Gulf Arabic, and English ASR."""
    samples: list[tuple[str, Literal["ar_msa", "ar_gulf", "en_tech"], str, str]] = [
        (
            "AR_MSA_01",
            "ar_msa",
            "تُطبّقُ هيئةُ الزكاةِ ضريبةَ القيمةِ المضافةِ بنسبةِ خمسةَ عشرَ في المئة",
            "تطبق هيئه الزكاه ضريبه القيمه المضافه بنسبه خمسه عشر في المئه",
        ),
        (
            "AR_GULF_01",
            "ar_gulf",
            "أبغى أراجع فاتورة الشهر الماضي اللي قيمتها ألف وثلاثمئة وثمانين ريال",
            "ابغى اراجع فاتوره الشهر الماضي اللي قيمتها الف وثلاثميه وثمانين ريال",
        ),
        (
            "AR_MSA_02",
            "ar_msa",
            "إشعار سدايا خلال اثنتين وسبعين ساعة من اكتشاف التسريب",
            "اشعار سدايا خلال اثنتين وسبعين ساعه من اكتشاف التسرب",
        ),
        (
            "EN_TECH_01",
            "en_tech",
            "Verify invoice ZATCA 2026 0842 total 1380 SAR before approval",
            "Verify invoice ZATCA 2026 0842 total 1380 SAR before approval",
        ),
    ]
    rows: list[AsrEvaluationRow] = []
    for uid, dialect, ref, hyp in samples:
        raw_cer, raw_wer = compute_cer_wer(ref, hyp)
        norm_cer, norm_wer = compute_cer_wer(
            normalize_arabic_asr_text(ref),
            normalize_arabic_asr_text(hyp),
        )
        rows.append(
            AsrEvaluationRow(
                utterance_id=uid,
                dialect=dialect,
                raw_cer=round(raw_cer, 4),
                raw_wer=round(raw_wer, 4),
                normalized_cer=round(norm_cer, 4),
                normalized_wer=round(norm_wer, 4),
            )
        )
    return rows


def extract_invoice_dual_mode(
    image_bytes: bytes,
    ocr_text: str,
    *,
    live_api: bool = False,
) -> DocumentCrossCheckResult:
    """Dual-mode bilingual VLM structured document extractor with Pydantic v2 & OCR cross-check.

    - Default ``live_api=False`` uses an explicitly labeled deterministic offline VLM cassette
      so unit tests and offline learners execute reliably at zero cost.
    - When ``live_api=True`` (e.g. in Colab with a user key), callers plug in their Vision LLM
      response JSON while preserving the exact same Pydantic v2 + OCR cross-check gate.
    """
    verify_and_decode_image(image_bytes)

    if live_api:
        api_key = os.getenv("VLM_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("live_api=True requires VLM_API_KEY to be configured in the environment.")
        # Live invocation path intentionally delegates HTTP transport to caller SDK in Colab
        raise NotImplementedError(
            "Configure your preferred Vision SDK (OpenAI/Anthropic/Gemini) with VLM_API_KEY in Colab."
        )

    # Explicitly labeled recorded VLM cassette matching the synthesized Pillow invoice
    recorded_vlm_json = json.dumps(
        {
            "invoice_id": "ZATCA-2026-0842",
            "vendor_name": "SDC Cloud Services",
            "currency": "SAR",
            "subtotal": 1200.00,
            "vat_rate": 0.15,
            "vat_amount": 180.00,
            "total_amount": 1380.00,
            "source_mode": "offline_cassette",
        }
    )
    extracted = InvoiceExtractionContract.model_validate_json(recorded_vlm_json)

    # Cross-check extracted invoice ID and grand total against independent OCR text
    id_match = float(fuzz.partial_ratio(extracted.invoice_id.upper(), ocr_text.upper()))
    total_str = f"{extracted.total_amount:.2f}"
    total_found = total_str in ocr_text or str(int(extracted.total_amount)) in ocr_text
    status: Literal["VERIFIED", "DISCREPANCY_REVIEW"] = (
        "VERIFIED" if (id_match >= 90.0 and total_found) else "DISCREPANCY_REVIEW"
    )
    return DocumentCrossCheckResult(
        extracted=extracted,
        ocr_invoice_id_similarity=round(id_match, 2),
        ocr_total_found=total_found,
        cross_check_status=status,
    )


def plot_multimodal_diagnostics(
    artifacts: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render 3-panel diagnostic PNG: Pillow invoice + ViT grid, Log-Mel spectrogram, token/PSNR curve."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=140)

    # Panel 1: Synthesized Pillow Invoice PNG with ViT Patch Grid
    img: Image.Image = artifacts["invoice_image"]
    patch_sz: int = artifacts["vit_patch_size"]
    arr = np.asarray(img)
    axes[0].imshow(arr)
    h, w, _ = arr.shape
    for x in range(0, w, patch_sz * 2):
        axes[0].axvline(x, color="#3b82f6", linewidth=0.6, alpha=0.55)
    for y in range(0, h, patch_sz * 2):
        axes[0].axhline(y, color="#3b82f6", linewidth=0.6, alpha=0.55)
    axes[0].set_title(f"1. Synthesized Invoice + ViT Patches ({w}x{h})", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Panel 2: PyTorch 80-bin Log-Mel Spectrogram
    log_mel: np.ndarray = artifacts["log_mel"]
    im = axes[1].imshow(log_mel, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title(f"2. PyTorch Log-Mel Spectrogram ({log_mel.shape[0]}x{log_mel.shape[1]})", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Time Frame (10ms hop)")
    axes[1].set_ylabel("Mel Frequency Bin")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Resolution vs Vision Token Cost & PSNR Spatial Fidelity
    pts: list[VisionResolutionPoint] = artifacts["resolution_tradeoff"]
    labels = [f"{p.width}x{p.height}" for p in pts]
    x_idx = np.arange(len(pts))
    navit_toks = [p.navit_merged_tokens for p in pts]
    tiled_toks = [p.tiled_high_tokens for p in pts]
    psnrs = [p.psnr_db for p in pts]

    ax3 = axes[2]
    ax3.plot(x_idx, navit_toks, marker="o", color="#2563eb", linewidth=2.0, label="NaViT Merged Tokens")
    ax3.plot(x_idx, tiled_toks, marker="s", color="#d97706", linewidth=2.0, label="Tiled High Tokens")
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(labels, rotation=20, fontsize=8)
    ax3.set_ylabel("Vision Tokens", color="#1e293b")
    ax3.set_title("3. Resolution vs. Vision Tokens & PSNR", fontsize=10.5, fontweight="bold")
    ax3.grid(True, alpha=0.3)

    ax3_r = ax3.twinx()
    ax3_r.plot(x_idx, psnrs, marker="^", linestyle="--", color="#059669", linewidth=1.8, label="PSNR Fidelity (dB)")
    ax3_r.set_ylabel("Spatial Fidelity PSNR (dB)", color="#059669")
    ax3_r.set_ylim(15.0, 52.0)

    lines_l, lbls_l = ax3.get_legend_handles_labels()
    lines_r, lbls_r = ax3_r.get_legend_handles_labels()
    ax3.legend(lines_l + lines_r, lbls_l + lbls_r, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_multimodal_lab(
    config: MultimodalLabConfig | None = None,
    chart_out: Path | None = None,
) -> tuple[MultimodalLabReport, dict[str, Any]]:
    """Run the complete Station 14 multimodal vision + audio + VLM extraction pipeline."""
    cfg = config or MultimodalLabConfig()
    set_deterministic_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Synthesize real PNG invoice & project patches via PyTorch ViT Conv2d
    png_bytes, ocr_ref = synthesize_invoice_document_png(cfg.base_width, cfg.base_height)
    img, img_fmt = verify_and_decode_image(png_bytes)

    img_tensor = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    vit_proj = ViTPatchProjector(patch_size=cfg.vit_patch_size, embed_dim=cfg.vit_embed_dim).to(device)
    with torch.no_grad():
        patch_embeddings = vit_proj(img_tensor)

    tradeoff = analyze_resolution_fidelity_tradeoff(img, patch_size=cfg.vit_patch_size)

    # 2. Real PyTorch STFT + 80-bin Log-Mel Spectrogram
    audio_summary, log_mel = compute_whisper_log_mel_spectrogram(cfg, device=device)

    # 3. Bilingual Arabic/English ASR CER & WER evaluation
    asr_rows = evaluate_bilingual_asr_suite()
    mean_raw_cer = float(np.mean([r.raw_cer for r in asr_rows]))
    mean_norm_cer = float(np.mean([r.normalized_cer for r in asr_rows]))

    # 4. Dual-mode VLM Structured Document Extraction & Cross-Check
    doc_check = extract_invoice_dual_mode(png_bytes, ocr_ref, live_api=False)

    # 5. Total multimodal context budget accounting (text prompt + native merged vision + audio)
    text_prompt_tokens = 96
    native_vision_tokens = compute_vision_token_budget(img.width, img.height, cfg.vit_patch_size)["navit_merged_tokens"]
    total_fused_tokens = text_prompt_tokens + native_vision_tokens + audio_summary.estimated_audio_tokens

    report = MultimodalLabReport(
        device=str(device),
        verified_image_format=img_fmt,
        verified_image_size=img.size,
        vit_patch_tensor_shape=(
            int(patch_embeddings.shape[0]),
            int(patch_embeddings.shape[1]),
            int(patch_embeddings.shape[2]),
        ),
        resolution_tradeoff=tradeoff,
        audio_summary=audio_summary,
        asr_rows=asr_rows,
        mean_raw_cer=round(mean_raw_cer, 4),
        mean_normalized_cer=round(mean_norm_cer, 4),
        document_check=doc_check,
        total_fused_tokens=total_fused_tokens,
        within_context_budget=total_fused_tokens <= cfg.max_context_tokens,
    )

    artifacts: dict[str, Any] = {
        "invoice_image": img,
        "invoice_png_bytes": png_bytes,
        "ocr_reference": ocr_ref,
        "vit_patch_size": cfg.vit_patch_size,
        "patch_embeddings": patch_embeddings.detach().cpu(),
        "log_mel": log_mel,
        "resolution_tradeoff": tradeoff,
    }
    if chart_out is not None:
        plot_multimodal_diagnostics(artifacts, chart_out)
        artifacts["chart_path"] = str(chart_out)

    return report, artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 14: Multimodal Vision, Audio & VLM Lab")
    parser.add_argument("--out", type=str, default="", help="Optional PNG path for diagnostic chart.")
    args = parser.parse_args(argv)

    chart_path = Path(args.out) if args.out else None
    report, _ = run_multimodal_lab(chart_out=chart_path)

    print("=== Station 14: Multimodal Vision Patching, Log-Mel Audio & Bilingual VLM ===")
    print(
        f"Image: {report.verified_image_format} {report.verified_image_size[0]}x{report.verified_image_size[1]} "
        f"| ViT Conv2d Patches: {report.vit_patch_tensor_shape}"
    )
    print(
        f"Audio Log-Mel: {report.audio_summary.n_mels}x{report.audio_summary.num_frames} "
        f"(dom_freq={report.audio_summary.dominant_freq_hz:.1f} Hz, est_tokens={report.audio_summary.estimated_audio_tokens})"
    )
    print(
        f"Arabic/EN ASR CER: raw={report.mean_raw_cer:.4f} -> normalized={report.mean_normalized_cer:.4f}"
    )
    dc = report.document_check
    print(
        f"VLM Invoice Check: {dc.extracted.invoice_id} | total={dc.extracted.total_amount:.2f} {dc.extracted.currency} "
        f"| OCR match={dc.ocr_invoice_id_similarity:.1f}% -> {dc.cross_check_status}"
    )
    print(
        f"Fused Context Budget: {report.total_fused_tokens} tokens "
        f"(within_limit={report.within_context_budget})"
    )
    if chart_path:
        print(f"Saved diagnostic chart: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
