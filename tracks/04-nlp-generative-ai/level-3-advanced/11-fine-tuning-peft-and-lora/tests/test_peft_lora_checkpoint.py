"""Proof-of-Build checkpoint tests for Track 04 / Station 11 (PEFT, LoRA & Corpus Curation)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt


def test_bilingual_curation_minhash_lsh_and_decontamination(
    sdc_t04_s11_mod: Any,
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Quality filter, MinHash LSH dedup, and 13-gram/rapidfuzz decontamination remove all planted hazards."""
    report, artifacts = sdc_t04_s11_lab_bundle
    cur = report.curation

    assert cur.raw_doc_count == 10
    assert set(cur.rejected_quality_ids) == {"junk_html_boilerplate", "junk_repetition_loop"}
    assert cur.after_quality_filter == 8

    # Both Arabic and English near-duplicates caught via MinHash LSH + Jaccard check
    assert len(cur.lsh_duplicate_pairs) == 2
    assert cur.after_lsh_dedup == 6

    # Both exact 13-gram ArabicMMLU and fuzzy English probe leaks caught
    assert set(cur.contaminated_doc_ids) == {
        "contaminated_arabicmmlu_exact",
        "contaminated_arabicmmlu_fuzzy",
    }
    assert cur.after_decontamination == 4
    assert len(artifacts["clean_doc_ids"]) == 4

    # Analytical LSH S-curve sanity check: P(J=0.8) >> P(J=0.2)
    expected_p08 = 1.0 - (1.0 - 0.8**4) ** 8
    assert math.isclose(cur.lsh_collision_prob_j08, round(expected_p08, 4), abs_tol=1e-4)
    assert cur.lsh_collision_prob_j08 > 0.98
    assert cur.lsh_collision_prob_j02 < 0.02


def test_peft_lora_training_frozen_base_and_assistant_masking(
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Real PEFT LoRA trains only adapter parameters, keeps base weights bit-exact frozen, and masks prompts."""
    report, artifacts = sdc_t04_s11_lab_bundle

    assert report.trainable_params > 0
    assert report.trainable_params < report.total_params
    assert report.prompt_tokens_masked > 0
    assert report.assistant_tokens_supervised > 0
    assert report.base_weights_max_drift == 0.0
    assert report.final_loss < report.initial_loss * 0.70
    assert len(artifacts["loss_history"]) == 12


def test_4d_block_diagonal_packing_eliminates_cross_document_bleed(
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Mutating doc 1 corrupts doc 2 logits under naive packing, but causes zero bleed with 4D block-diagonal mask."""
    report, _ = sdc_t04_s11_lab_bundle
    pa = report.packing_audit

    assert pa.packed_seq_len == pa.doc1_len + pa.doc2_len
    assert pa.naive_cross_doc_max_diff > 1e-3
    assert pa.isolated_4d_cross_doc_max_diff < 1e-5


def test_safetensors_reload_and_merge_unload_parity(
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """SafeTensors adapter reload and merge_and_unload() match live PEFT forward logits tightly."""
    report, _ = sdc_t04_s11_lab_bundle

    assert len(report.safetensors_sha256) == 64
    assert report.safetensors_reload_max_diff < 1e-5
    assert report.merge_unload_max_diff < 5e-5


def test_7b_vram_budgets_show_qlora_fits_colab_t4(
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Analytical 7.6B VRAM breakdown confirms Full FT > LoRA BF16 > QLoRA NF4, with only QLoRA fitting T4 16 GB."""
    report, _ = sdc_t04_s11_lab_bundle
    by_name = {b.method: b for b in report.vram_7b_budgets}
    full_ft = by_name["Full FT (BF16 + AdamW)"]
    lora_bf16 = by_name["LoRA (BF16 Base, r=16)"]
    qlora_nf4 = by_name["QLoRA (4-bit NF4 + DQ, r=16)"]

    assert full_ft.total_gb > 100.0
    assert not full_ft.fits_colab_t4_16gb
    assert lora_bf16.total_gb < full_ft.total_gb * 0.25
    assert not lora_bf16.fits_colab_t4_16gb
    assert qlora_nf4.total_gb < 10.0
    assert qlora_nf4.fits_colab_t4_16gb


def test_diagnostic_plot_renders_nonempty_png(
    sdc_t04_s11_mod: Any,
    sdc_t04_s11_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """3-panel diagnostic figure exports a valid non-empty PNG offline."""
    matplotlib.use("Agg")
    report, artifacts = sdc_t04_s11_lab_bundle
    out_png = tmp_path / "station11_diag.png"
    fig = sdc_t04_s11_mod.plot_peft_lora_diagnostics(report, artifacts, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
