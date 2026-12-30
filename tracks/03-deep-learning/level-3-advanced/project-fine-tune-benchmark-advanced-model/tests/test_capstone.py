"""Proof-of-Build acceptance tests for Track 03 / Level 3 Capstone (SwiGLU PEFT, KD & SafeTensors)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def test_swiglu_peft_lora_and_dora_parity_and_vram(sdc_t03_p3_report: Any) -> None:
    """Full-FT, LoRA (r=4), and DoRA (r=4) adapt cleanly with zero base drift and < 1e-5 merge parity."""
    assert sdc_t03_p3_report.source_pretrain_acc >= 0.88

    full_r = sdc_t03_p3_report.full_ft
    lora_r = sdc_t03_p3_report.lora
    dora_r = sdc_t03_p3_report.dora

    assert full_r.trainable_pct == 100.0
    assert lora_r.trainable_pct < 20.0
    assert dora_r.trainable_pct < 22.0
    assert lora_r.bf16_adamw_state_kib < full_r.bf16_adamw_state_kib * 0.40

    assert lora_r.step0_max_diff == 0.0
    assert lora_r.base_weight_drift == 0.0
    assert lora_r.merge_max_abs_diff < 1e-5

    assert dora_r.step0_max_diff < 1e-5
    assert dora_r.base_weight_drift == 0.0
    assert dora_r.merge_max_abs_diff < 1e-5

    assert lora_r.val_accuracy >= sdc_t03_p3_report.zero_shot_target_acc + 0.20
    assert dora_r.val_accuracy >= sdc_t03_p3_report.zero_shot_target_acc + 0.20


def test_teacher_to_student_kd_beats_scratch(sdc_t03_p3_report: Any) -> None:
    """Distilled compact Student outperforms identical Scratch Student with > 20x compression."""
    kd = sdc_t03_p3_report.distillation
    assert kd.compression_ratio >= 20.0
    assert kd.teacher_val_acc >= 0.85
    assert kd.distilled_student_val_acc > kd.scratch_student_val_acc + 0.04


def test_safetensors_adapter_and_merged_checkpoints(
    sdc_t03_p3_report: Any,
    sdc_t03_p3_artifacts_dir: Path,
) -> None:
    """Adapter-only and merged SafeTensors checkpoints verify SHA-256 and exact reload parity."""
    ck = sdc_t03_p3_report.checkpoint_audit
    assert (sdc_t03_p3_artifacts_dir / "lora_adapter_only.safetensors").is_file()
    assert (sdc_t03_p3_artifacts_dir / "swiglu_lora_merged.safetensors").is_file()
    assert ck.adapter_file_bytes < ck.merged_file_bytes
    assert ck.adapter_vs_merged_reduction_pct > 75.0
    assert len(ck.adapter_sha256) == 64
    assert len(ck.merged_sha256) == 64
    assert ck.adapter_reload_max_abs_diff == 0.0
    assert ck.merged_reload_max_abs_diff == 0.0


def test_scaled_7b_vram_projections(sdc_t03_p3_report: Any) -> None:
    """7B VRAM projection verifies QLoRA saves > 95% state memory vs Full-FT."""
    rows = {r.strategy: r for r in sdc_t03_p3_report.scaled_7b_vram}
    qlora = next(r for k, r in rows.items() if k.startswith("QLoRA"))
    assert qlora.total_state_gib < 5.0
    assert qlora.savings_vs_full_pct > 95.0


def test_cli_emits_valid_pydantic_json_report(
    sdc_t03_p3_pkg: Any,
    sdc_t03_p3_starter_dir: Path,
    tmp_path: Path,
) -> None:
    """CLI run_l3_benchmark.py runs cleanly and emits a valid L3PEFTBenchmarkReport JSON."""
    json_path = tmp_path / "l3_report.json"
    art_dir = tmp_path / "cli_artifacts"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
        }
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(sdc_t03_p3_starter_dir / "l3_peft_pkg" / "run_l3_benchmark.py"),
            "--artifacts-dir",
            str(art_dir),
            "--report-json",
            str(json_path),
        ],
        cwd=sdc_t03_p3_starter_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = sdc_t03_p3_pkg.L3PEFTBenchmarkReport.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
    assert parsed.lora.merge_max_abs_diff < 1e-5
    assert parsed.checkpoint_audit.adapter_reload_max_abs_diff == 0.0
