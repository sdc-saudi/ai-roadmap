"""Proof-of-Build acceptance tests for Track 03 / Level 4 Capstone (All 5 Release Scenarios)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import torch


def test_package_metadata_and_cli_entrypoint(sdc_t03_p4_starter_dir: Path) -> None:
    """Verify PEP 735 pyproject.toml structure, sdc-dl-release CLI entrypoint, and legacy stub removal."""
    assert not (sdc_t03_p4_starter_dir / "scalable_dl_pipeline.py").exists()
    pyproject = tomllib.loads((sdc_t03_p4_starter_dir / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["sdc-dl-release"] == "scalable_dl_pkg.cli:main"
    assert "dev" in pyproject["dependency-groups"]


def test_scenario_1_clean_promotion_and_full_pipeline_parity(
    sdc_t03_p4_clean_run: tuple[Path, Any],
) -> None:
    """Scenario 1: Clean promotion (exit 0), SafeTensors, ONNX parity < 1e-4, LoRA merge < 1e-5, INT8 & Student-t."""
    work_dir, report = sdc_t03_p4_clean_run
    assert report.release_status == "PROMOTED"
    assert report.exit_code == 0
    assert report.failing_gates == []
    assert report.dataset_integrity_ok is True
    assert len(report.dataset_sha256) == 64
    assert report.grad_accum_parity_max_diff < 1e-5

    # Student-t multi-seed stats
    assert report.multiseed_stats.mean_acc >= 0.85
    assert report.multiseed_stats.t_critical_95 > 2.5

    # LoRA merge, Per-Channel INT8, SafeTensors & ONNX Runtime parity
    comp = report.compression_export
    assert comp.lora_trainable_params > 0
    assert comp.lora_merge_max_abs_diff < 1e-5
    assert comp.int8_compression_ratio > 3.0
    assert comp.int8_avg_sqnr_db > 30.0
    assert len(comp.safetensors_sha256) == 64
    assert comp.safetensors_roundtrip_diff == 0.0
    assert comp.onnx_parity_passed is True
    assert comp.onnx_max_abs_diff < 1e-4
    assert (work_dir / "artifacts" / comp.safetensors_path).is_file()
    assert (work_dir / "artifacts" / comp.onnx_path).is_file()

    # Live subgroup parity, FGSM robustness, calibration ECE & PDPL Model Card
    assert len(report.subgroup_accuracies) == 3
    assert report.max_subgroup_gap <= 0.05
    assert report.fgsm_accuracy >= 0.70
    assert report.calibration_ece <= 0.12
    assert report.model_card_pdpl_ok is True


def test_scenario_2_tail_row_dataset_tampering_rejected(
    sdc_t03_p4_pkg: Any,
    tmp_path: Path,
) -> None:
    """Scenario 2: Modifying the very last row of the dataset CSV triggers exit 1 DATA_INTEGRITY_MISMATCH."""
    csv_path = tmp_path / "dataset.csv"
    expected_sha = sdc_t03_p4_pkg.save_multicohort_dataset_csv(csv_path, seed=11)

    # Tamper only the final row's label to prove full streaming SHA-256 catches tail tampering
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    cols = lines[-1].split(",")
    cols[-2] = str((int(cols[-2]) + 1) % 3)
    lines[-1] = ",".join(cols)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = sdc_t03_p4_pkg.PipelineReleaseConfig(seeds=(11, 22), base_epochs=12, lora_epochs=6)
    report = sdc_t03_p4_pkg.run_release_pipeline(
        work_dir=tmp_path / "run_tampered",
        dataset_csv=csv_path,
        expected_dataset_sha256=expected_sha,
        config=cfg,
        device=torch.device("cpu"),
    )
    assert report.release_status == "REJECTED"
    assert report.exit_code == 1
    assert report.dataset_integrity_ok is False
    assert "DATA_INTEGRITY_MISMATCH" in report.failing_gates


def test_scenario_3_onnx_skew_corruption_rejected(
    sdc_t03_p4_pkg: Any,
    tmp_path: Path,
) -> None:
    """Scenario 3: Numerical skew in ONNX Runtime output triggers exit 1 ONNX_PARITY_BREACH."""
    cfg = sdc_t03_p4_pkg.PipelineReleaseConfig(seeds=(11, 22), base_epochs=12, lora_epochs=6)
    report = sdc_t03_p4_pkg.run_release_pipeline(
        work_dir=tmp_path / "run_onnx_skew",
        config=cfg,
        device=torch.device("cpu"),
        onnx_injected_skew=0.05,
    )
    assert report.release_status == "REJECTED"
    assert report.exit_code == 1
    assert report.compression_export.onnx_parity_passed is False
    assert any("ONNX_PARITY_BREACH" in g for g in report.failing_gates)


def test_scenario_4_real_subgroup_disparity_breach_rejected(
    sdc_t03_p4_pkg: Any,
    tmp_path: Path,
) -> None:
    """Scenario 4: Real cohort label shift causes live subgroup accuracy disparity -> exit 1 (reachable gate!)."""
    cfg = sdc_t03_p4_pkg.PipelineReleaseConfig(
        seeds=(11, 22),
        base_epochs=16,
        lora_epochs=6,
        min_mean_val_acc=0.40,
        min_fgsm_acc=0.20,
        max_ece=0.50,
        max_subgroup_gap=0.05,
    )
    report = sdc_t03_p4_pkg.run_release_pipeline(
        work_dir=tmp_path / "run_fairness_breach",
        config=cfg,
        device=torch.device("cpu"),
        corrupt_cohort_idx=2,
    )
    assert report.release_status == "REJECTED"
    assert report.exit_code == 1
    assert report.max_subgroup_gap > 0.05
    assert any("SUBGROUP_DISPARITY_BREACH" in g for g in report.failing_gates)


def test_scenario_5_fgsm_robustness_and_ece_breach_cli_rejected(
    sdc_t03_p4_pkg: Any,
    tmp_path: Path,
    capsys: Any,
) -> None:
    """Scenario 5: High FGSM perturbation & tight ECE ceiling trigger exit 1 via deterministic CLI."""
    rc = sdc_t03_p4_pkg.main(
        [
            "--work-dir",
            str(tmp_path / "run_fgsm_ece_breach"),
            "--fgsm-eps",
            "1.25",
            "--logit-temperature",
            "8.0",
            "--min-fgsm-acc",
            "0.85",
            "--max-ece",
            "0.10",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["release_status"] == "REJECTED"
    gates_joined = " ".join(payload["failing_gates"])
    assert "FGSM_ROBUSTNESS_BREACH" in gates_joined
    assert "CALIBRATION_ECE_BREACH" in gates_joined
