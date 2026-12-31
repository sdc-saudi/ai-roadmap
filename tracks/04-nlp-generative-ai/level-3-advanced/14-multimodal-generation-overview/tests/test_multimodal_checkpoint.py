"""Proof-of-Build checkpoint tests for Track 04 / Station 14 (Multimodal Generation & VLM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError


def test_pillow_image_verification_and_vit_patch_projection(
    sdc_t04_s14_mod: Any,
    sdc_t04_s14_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Magic-byte guard must reject spoofed payloads while ViT Conv2d projects exact patch counts."""
    report, _ = sdc_t04_s14_bundle
    assert report.verified_image_format == "PNG"
    assert report.verified_image_size == (768, 512)
    # 768/32 = 24, 512/32 = 16 -> 384 exact patches of dim 64
    assert report.vit_patch_tensor_shape == (1, 384, 64)

    with pytest.raises(ValueError, match="magic bytes"):
        sdc_t04_s14_mod.verify_and_decode_image(b"NOT_A_REAL_IMAGE_HEADER")


def test_vision_token_budget_and_psnr_monotonic_tradeoff(
    sdc_t04_s14_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Higher resolution must increase vision tokens and improve spatial PSNR up to native scale."""
    report, _ = sdc_t04_s14_bundle
    pts = report.resolution_tradeoff
    assert len(pts) == 5
    # Token budgets increase with image area
    assert pts[0].navit_merged_tokens < pts[2].navit_merged_tokens < pts[-1].navit_merged_tokens
    # Spatial fidelity improves from 0.25x downscale to native 1.0x
    assert pts[0].psnr_db < pts[1].psnr_db < pts[3].psnr_db


def test_pytorch_stft_log_mel_spectrogram_shape_and_range(
    sdc_t04_s14_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """PyTorch STFT + Mel filterbank must produce valid finite 80-bin Log-Mel features."""
    report, artifacts = sdc_t04_s14_bundle
    log_mel = artifacts["log_mel"]
    assert log_mel.shape[0] == 80
    assert log_mel.shape[1] == report.audio_summary.num_frames
    assert np.all(np.isfinite(log_mel))
    assert 180.0 <= report.audio_summary.dominant_freq_hz <= 260.0


def test_arabic_asr_cer_wer_normalization_tradeoff(
    sdc_t04_s14_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Arabic orthographic normalization must significantly lower CER on diacritized MSA/Gulf text."""
    report, _ = sdc_t04_s14_bundle
    by_id = {r.utterance_id: r for r in report.asr_rows}
    assert by_id["AR_MSA_01"].raw_cer > 0.15
    assert by_id["AR_MSA_01"].normalized_cer == 0.0
    assert by_id["AR_GULF_01"].normalized_cer < by_id["AR_GULF_01"].raw_cer
    assert by_id["EN_TECH_01"].raw_wer == 0.0


def test_vlm_pydantic_contract_arithmetic_and_png_export(
    sdc_t04_s14_mod: Any,
    sdc_t04_s14_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """Pydantic v2 contract must verify valid invoice arithmetic, reject tampered totals, and plot PNG."""
    report, artifacts = sdc_t04_s14_bundle
    assert report.document_check.cross_check_status == "VERIFIED"
    assert report.document_check.ocr_total_found is True
    assert report.within_context_budget is True

    with pytest.raises(ValidationError):
        sdc_t04_s14_mod.InvoiceExtractionContract(
            invoice_id="ZATCA-2026-0842",
            vendor_name="SDC Cloud Services",
            currency="SAR",
            subtotal=1200.0,
            vat_rate=0.15,
            vat_amount=180.0,
            total_amount=1999.0,  # Tampered grand total must fail Pydantic validator
            source_mode="offline_cassette",
        )

    out_png = tmp_path / "station14_multimodal.png"
    sdc_t04_s14_mod.plot_multimodal_diagnostics(artifacts, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
