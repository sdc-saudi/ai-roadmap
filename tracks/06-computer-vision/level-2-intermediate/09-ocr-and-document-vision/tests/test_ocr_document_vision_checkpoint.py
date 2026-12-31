"""Proof-of-build checkpoint tests for Track 06 / Station 09 (Bilingual ZATCA OCR & CTC Vision)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_perspective_deskewing_and_layout_region_segmentation(sdc_t06_s09_report: dict[str, Any]) -> None:
    """Verify cv2 contour + getPerspectiveTransform/warpPerspective rectifies skewed ZATCA invoice."""
    dk = sdc_t06_s09_report["deskew"]
    assert dk["corner_rmse_px"] < 3.5, f"Corner localization RMSE too high: {dk['corner_rmse_px']}"
    assert dk["rectified_rgb"].shape == (420, 320, 3)

    region_names = [r["name"] for r in dk["layout_regions"]]
    assert region_names[:3] == ["header", "line_items", "totals"]


def test_vertical_projection_isolates_latin_but_fails_on_cursive_arabic(
    sdc_t06_s09_report: dict[str, Any],
) -> None:
    """Verify quantitative proof: vertical slicing isolates spaced Latin chars but fails on connected Arabic."""
    pp = sdc_t06_s09_report["projection_proof"]
    assert abs(pp["latin_vertical_segments"] - pp["latin_true_chars"]) <= 1
    assert pp["arabic_true_chars"] == 17
    assert pp["arabic_vertical_segments"] <= 10
    assert pp["arabic_under_segmentation_rate"] >= 0.40


def test_pytorch_conv_bigru_ctc_convergence_and_blank_collapse(sdc_t06_s09_report: dict[str, Any]) -> None:
    """Verify PyTorch Conv+BiGRU+CTCLoss converges without character boxes and enforces blank collapse."""
    ct = sdc_t06_s09_report["ctc"]
    assert ct["final_ctc_loss"] < 0.35 * ct["initial_ctc_loss"]
    assert ct["val_cer"] <= 0.08
    assert ct["repeat_with_blank_decoded"] == "11"
    assert ct["repeat_without_blank_decoded"] == "1"


def test_rapidfuzz_arabic_cer_normalization_and_pydantic_zatca_gate(
    sdc_t06_s09_mod: Any,
    sdc_t06_s09_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify Arabic CER normalization, Pydantic v2 15% Saudi VAT gate, and CLI PNG export."""
    ex = sdc_t06_s09_report["extraction"]
    assert ex["raw_arabic_cer"] > 0.25
    assert ex["normalized_arabic_cer"] < 0.05
    assert ex["normalized_arabic_wer"] == 0.0

    # Classic regex blindly accepts corrupted 1880.00 total and fails on Arabic layout, whereas Pydantic catches it
    assert ex["regex_silently_accepted_corrupted_total"] is True
    assert ex["pydantic_caught_corrupted_total"] is True
    assert ex["regex_failed_on_arabic_layout"] is True
    assert ex["vlm_pydantic_suite_accuracy"] > ex["regex_suite_accuracy"]

    out_png = tmp_path / "s09_ocr_diag.png"
    rc = sdc_t06_s09_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
