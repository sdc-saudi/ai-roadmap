"""Proof-of-Build acceptance tests for Track 03 / Station 14 (LoRA, DoRA, QLoRA & SafeTensors)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def test_lora_step0_identity_frozen_base_and_exact_merge(sdc_t03_s14_mod: Any, sdc_t03_s14_report: Any) -> None:
    """LoRA starts at exact zero-delta identity, keeps W0 frozen, and merges bit-tight (< 1e-5)."""
    lora = sdc_t03_s14_report.lora
    assert lora.step0_max_diff == 0.0
    assert lora.base_weight_drift == 0.0
    assert lora.merge_max_abs_diff < 1e-5
    assert lora.trainable_pct < 30.0
    assert lora.val_accuracy >= sdc_t03_s14_report.zero_shot_target_acc + 0.25

    # Standalone single-layer unit check
    torch.manual_seed(7)
    base = nn.Linear(16, 12)
    layer = sdc_t03_s14_mod.LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(5, 16)
    with torch.inference_mode():
        assert float((layer(x) - base(x)).abs().max().item()) == 0.0
    layer.lora_B.data.normal_(0.0, 0.2)
    merged = layer.merge_weights()
    with torch.inference_mode():
        assert float((layer(x) - merged(x)).abs().max().item()) < 1e-5


def test_dora_weight_decomposition_and_exact_merge(sdc_t03_s14_mod: Any, sdc_t03_s14_report: Any) -> None:
    """DoRA decouples magnitude & direction, starts at base parity, adapts strongly, and merges < 1e-5."""
    dora = sdc_t03_s14_report.dora
    assert dora.step0_max_diff < 1e-5
    assert dora.base_weight_drift == 0.0
    assert dora.merge_max_abs_diff < 1e-5
    assert dora.trainable_params > sdc_t03_s14_report.lora.trainable_params
    assert dora.val_accuracy >= sdc_t03_s14_report.zero_shot_target_acc + 0.25

    torch.manual_seed(11)
    base = nn.Linear(12, 10)
    dora_layer = sdc_t03_s14_mod.DoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(4, 12)
    with torch.inference_mode():
        assert float((dora_layer(x) - base(x)).abs().max().item()) < 1e-5
    dora_layer.lora_B.data.normal_(0.0, 0.15)
    dora_layer.magnitude.data.mul_(1.15)
    merged = dora_layer.merge_weights()
    with torch.inference_mode():
        assert float((dora_layer(x) - merged(x)).abs().max().item()) < 1e-5


def test_qlora_7b_vram_accounting(sdc_t03_s14_report: Any) -> None:
    """7B model VRAM math verifies Full-FT ~104.3 GiB, LoRA ~13.7 GiB, and QLoRA ~4.2 GiB (> 95% saved)."""
    rows = {r.strategy: r for r in sdc_t03_s14_report.vram_7b_table}
    full = next(r for k, r in rows.items() if k.startswith("Full"))
    lora = next(r for k, r in rows.items() if k.startswith("LoRA"))
    dora = next(r for k, r in rows.items() if k.startswith("DoRA"))
    qlora = next(r for k, r in rows.items() if k.startswith("QLoRA"))

    assert 104.0 < full.total_state_gib < 105.0
    assert 13.0 < lora.total_state_gib < 14.5
    assert lora.total_state_gib <= dora.total_state_gib < 15.0
    assert 3.5 < qlora.total_state_gib < 5.0
    assert qlora.savings_vs_full_pct > 95.0


def test_safetensors_adapter_only_checkpoint_parity(sdc_t03_s14_report: Any) -> None:
    """Adapter-only SafeTensors file is dramatically smaller and reloads with exact 0.0 parity."""
    st = sdc_t03_s14_report.safetensors_audit
    assert st.adapter_only_bytes < st.full_model_bytes
    assert st.size_reduction_pct > 65.0
    assert len(st.adapter_sha256) == 64
    assert st.reload_max_abs_diff == 0.0


def test_peft_diagnostics_png_export(sdc_t03_s14_mod: Any, sdc_t03_s14_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel plot writes a valid non-empty PNG artifact."""
    out_png = tmp_path / "peft_diag.png"
    fig = sdc_t03_s14_mod.plot_peft_diagnostics(sdc_t03_s14_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
