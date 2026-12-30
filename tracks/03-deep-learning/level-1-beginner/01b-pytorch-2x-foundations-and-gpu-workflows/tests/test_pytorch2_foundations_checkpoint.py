"""Proof-of-Build acceptance tests for Track 03 / Station 01b (PyTorch 2.x Foundations)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_nn_module_parameter_and_buffer_discipline(sdc_t03_s01b_report: dict[str, Any]) -> None:
    audit = sdc_t03_s01b_report["module_audit"]
    assert audit["weight_in_params"] is True
    assert audit["weight_in_state_dict"] is True
    assert audit["buffer_in_buffers"] is True
    assert audit["buffer_in_state_dict"] is True
    assert audit["buffer_requires_grad"] is False
    assert audit["plain_in_state_dict"] is False
    assert audit["plain_in_params_or_buffers"] is False
    assert audit["weight_moved_to_fp64"] is True
    assert audit["buffer_moved_to_fp64"] is True
    assert audit["plain_stuck_at_fp32"] is True


def test_seeded_dataloader_reproducibility(sdc_t03_s01b_report: dict[str, Any]) -> None:
    dl = sdc_t03_s01b_report["dataloader"]
    assert dl["num_batches"] == 4
    assert dl["first_batch_shape"] == (32, 16)
    assert dl["same_seed_exact_match"] is True
    assert dl["different_seed_changes_order"] is True


def test_train_eval_and_inference_mode_semantics(sdc_t03_s01b_report: dict[str, Any]) -> None:
    modes = sdc_t03_s01b_report["modes"]
    assert modes["train_mean_output_std"] > 0.05
    assert modes["eval_mean_output_std"] == 0.0
    assert modes["bn_mutated_in_train"] is True
    assert modes["bn_frozen_in_eval"] is True
    assert modes["nograd_requires_grad"] is False
    assert modes["nograd_is_inference"] is False
    assert modes["inference_mode_requires_grad"] is False
    assert modes["inference_mode_is_inference"] is True
    assert modes["nograd_vs_inference_parity"] is True


def test_safetensors_zero_pickle_roundtrip_and_sha256(sdc_t03_s01b_mod: Any, tmp_path: Path) -> None:
    model = sdc_t03_s01b_mod.CompactClassifier(in_features=12, hidden_dim=24, num_classes=3)
    ckpt_path = tmp_path / "weights.safetensors"
    manifest = sdc_t03_s01b_mod.save_and_verify_safetensors_checkpoint(model, ckpt_path)
    assert ckpt_path.is_file()
    assert manifest.format == "safetensors"
    assert len(manifest.sha256) == 64
    assert manifest.num_tensors == len(model.state_dict())
    assert manifest.bitwise_parity is True


def test_device_agnostic_amp_and_memory_math(sdc_t03_s01b_mod: Any, sdc_t03_s01b_report: dict[str, Any]) -> None:
    amp = sdc_t03_s01b_report["amp_compile"]
    assert amp["amp_used_bfloat16"] is True
    assert amp["torch_compile_available"] is True
    assert len(amp["graph_break_hazards"]) >= 3

    mem = sdc_t03_s01b_mod.estimate_training_memory_mb(1_000_000_000, precision="fp32")
    # 1B params * (4 weights + 4 grads + 8 AdamW states) = 16 bytes/param
    expected_total_mb = (1_000_000_000 * 16.0) / (1024.0 * 1024.0)
    assert abs(mem["total_mb"] - expected_total_mb) < 1e-6


def test_cli_out_png_export(sdc_t03_s01b_mod: Any, tmp_path: Path) -> None:
    out_png = tmp_path / "station01b_diag.png"
    rc = sdc_t03_s01b_mod.main(["--out", str(out_png)])
    assert rc == 0
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
