"""Proof-of-Build acceptance tests for Track 03 / Station 09 (Attention & Transformers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def test_rope_relative_inner_product_invariance_and_norm_preservation(
    sdc_t03_s09_report: dict[str, Any],
) -> None:
    s = sdc_t03_s09_report["summary"]
    assert s["rope_relative_max_diff"] < 1e-5
    assert s["rope_norm_max_diff"] < 1e-5


def test_gqa_einops_sdpa_parity_with_causal_and_padding_masks(
    sdc_t03_s09_report: dict[str, Any],
) -> None:
    s = sdc_t03_s09_report["summary"]
    parity = sdc_t03_s09_report["gqa_sdpa_parity"]
    assert s["gqa_sdpa_causal_max_diff"] < 1e-5
    assert s["gqa_sdpa_padded_max_diff"] < 1e-5
    assert s["causal_future_weight_max"] < 1e-8
    assert s["pad_key_weight_max"] < 1e-8
    assert parity["row_sum_err"] < 1e-6


def test_minigpt_block_uses_rmsnorm_swiglu_and_exact_kv_cache_parity(
    sdc_t03_s09_mod: Any,
    sdc_t03_s09_report: dict[str, Any],
) -> None:
    cfg = sdc_t03_s09_mod.AttentionLabConfig()
    model = sdc_t03_s09_mod.MiniGPT(cfg)
    assert isinstance(model.blocks[0].attn_norm, torch.nn.RMSNorm)
    assert isinstance(model.blocks[0].ffn, sdc_t03_s09_mod.SwiGLUFFN)
    assert model.blocks[0].attn.n_heads > model.blocks[0].attn.n_kv_heads

    s = sdc_t03_s09_report["summary"]
    assert s["kv_cache_parity_max_diff"] < 1e-5
    assert abs(s["kv_cache_gqa_memory_ratio"] - (cfg.n_kv_heads / cfg.n_heads)) < 1e-9

    scaling = sdc_t03_s09_report["scaling"]
    assert scaling["attn_matrix_mb"][-1] > scaling["attn_matrix_mb"][0] * 1000.0
    assert abs(scaling["gqa_to_mha_ratio"] - 0.25) < 1e-9


def test_minigpt_real_training_and_zero_future_peeking(
    sdc_t03_s09_report: dict[str, Any],
) -> None:
    s = sdc_t03_s09_report["summary"]
    assert s["train_final_loss"] < s["train_initial_loss"] * 0.25
    assert s["train_loss_drop_ratio"] >= 0.75
    assert s["train_copy_accuracy"] >= 0.90
    assert s["causal_future_peeking_diff"] == 0.0


def test_diagnostic_png_export(
    sdc_t03_s09_mod: Any,
    sdc_t03_s09_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "station09_attention.png"
    sdc_t03_s09_mod.plot_attention_diagnostics(sdc_t03_s09_report, out_path=out_png)
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
