"""Proof-of-Build acceptance tests for Track 02 Level 4 Graduation Capstone (5 Required Scenarios)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError


def _run_cli(starter_dir: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"
    env["PYTHONPATH"] = str(starter_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "model_validation_pkg.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_scenario_1_clean_promotion_and_verified_cryptographic_signature(
    sdc_t02_p4_pkg: Any,
    sdc_t02_p4_clean_report: Any,
    sdc_t02_p4_starter_dir: Path,
    tmp_path: Path,
) -> None:
    rep = sdc_t02_p4_clean_report
    p = rep.payload
    default_key = sdc_t02_p4_pkg.ValidationPolicyConfig().signing_key

    assert p.decision == "PROMOTE"
    assert p.exit_code == 0
    assert p.zero_entity_leakage is True
    assert p.failing_gates == []
    assert p.integrity_gate.passed is True
    assert p.integrity_gate.schema_valid is True
    assert p.onnx_parity_gate.passed is True
    assert p.onnx_parity_gate.max_abs_diff < 1e-5
    assert p.onnx_parity_gate.all_null_row_diff < 1e-5
    assert p.onnx_parity_gate.sklearn_roc_auc >= 0.78
    assert p.onnx_parity_gate.lgbm_roc_auc >= 0.78
    assert p.calibration_gate.passed is True
    assert p.fairness_gate.passed is True
    assert p.drift_gate.passed is True

    # Verify cryptographic SHA-256 + HMAC-SHA256 signature and tamper resistance
    assert len(rep.payload_sha256) == 64
    assert len(rep.hmac_sha256_signature) == 64
    assert sdc_t02_p4_pkg.verify_report_signature(rep, signing_key=default_key) is True
    assert sdc_t02_p4_pkg.verify_report_signature(rep, signing_key="wrong-key") is False

    tampered_dict = rep.model_dump(mode="json")
    tampered_dict["payload"]["decision"] = "BLOCKED"
    tampered_rep = sdc_t02_p4_pkg.SignedValidationReport.model_validate(tampered_dict)
    assert sdc_t02_p4_pkg.verify_report_signature(tampered_rep, signing_key=default_key) is False

    # Strict Pydantic v2 extra='forbid' check
    with pytest.raises(ValidationError):
        sdc_t02_p4_pkg.ValidationPolicyConfig(unknown_policy_knob=True)

    # CLI clean run exits 0 and writes verifiable signed JSON report
    out_json = tmp_path / "signed_report.json"
    proc = _run_cli(sdc_t02_p4_starter_dir, ["--scenario", "clean", "--out-json", str(out_json)], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert out_json.is_file()
    loaded = sdc_t02_p4_pkg.SignedValidationReport.model_validate(json.loads(out_json.read_text(encoding="utf-8")))
    assert loaded.payload.decision == "PROMOTE"
    assert sdc_t02_p4_pkg.verify_report_signature(loaded, signing_key=default_key) is True


def test_scenario_2_tail_row_data_tampering_rejected_by_streaming_sha256(
    sdc_t02_p4_pkg: Any, sdc_t02_p4_starter_dir: Path, tmp_path: Path
) -> None:
    # Direct proof: mutating ONLY the very last row alters full-dataset streaming SHA-256
    _, clean_test_df, _ = sdc_t02_p4_pkg.generate_validation_datasets(seed=42)
    f_orig = tmp_path / "orig.parquet"
    f_tail = tmp_path / "tail_tampered.parquet"
    clean_test_df.write_parquet(f_orig)
    last_idx = clean_test_df.height - 1
    mutated = pl.concat(
        [
            clean_test_df.slice(0, last_idx),
            clean_test_df.slice(last_idx, 1).with_columns(
                (pl.col("tenure_months") + 1.0).alias("tenure_months")
            ),
        ]
    )
    mutated.write_parquet(f_tail)
    sha_orig = sdc_t02_p4_pkg.compute_streaming_sha256(f_orig)
    sha_tail = sdc_t02_p4_pkg.compute_streaming_sha256(f_tail)
    assert sha_orig != sha_tail

    # End-to-end pipeline + CLI exit 1 on tampered-tail scenario
    rep = sdc_t02_p4_pkg.run_validation_pipeline(scenario="tampered-tail", work_dir=tmp_path / "run_tail")
    assert rep.payload.decision == "BLOCKED"
    assert rep.payload.exit_code == 1
    assert rep.payload.integrity_gate.sha256_match is False
    assert "integrity_sha256_schema" in rep.payload.failing_gates

    proc = _run_cli(sdc_t02_p4_starter_dir, ["--scenario", "tampered-tail"], tmp_path)
    assert proc.returncode == 1
    assert "integrity_sha256_schema" in proc.stdout


def test_scenario_3_onnx_training_serving_skew_corruption_rejected(
    sdc_t02_p4_pkg: Any, sdc_t02_p4_starter_dir: Path, tmp_path: Path
) -> None:
    rep = sdc_t02_p4_pkg.run_validation_pipeline(scenario="onnx-skew", work_dir=tmp_path / "run_skew")
    assert rep.payload.decision == "BLOCKED"
    assert rep.payload.exit_code == 1
    assert rep.payload.onnx_parity_gate.passed is False
    assert rep.payload.onnx_parity_gate.max_abs_diff > 1e-2
    assert "onnx_parity" in rep.payload.failing_gates

    proc = _run_cli(sdc_t02_p4_starter_dir, ["--scenario", "onnx-skew"], tmp_path)
    assert proc.returncode == 1
    assert "onnx_parity" in proc.stdout


def test_scenario_4_fairlearn_subgroup_disparity_violation_rejected(
    sdc_t02_p4_pkg: Any, sdc_t02_p4_starter_dir: Path, tmp_path: Path
) -> None:
    rep = sdc_t02_p4_pkg.run_validation_pipeline(scenario="fairness-violation", work_dir=tmp_path / "run_fair")
    assert rep.payload.decision == "BLOCKED"
    assert rep.payload.exit_code == 1
    assert rep.payload.fairness_gate.passed is False
    assert rep.payload.fairness_gate.eod > rep.payload.fairness_gate.max_eod
    assert rep.payload.fairness_gate.dpd > rep.payload.fairness_gate.max_dpd
    assert "fairness_eod_dpd" in rep.payload.failing_gates

    proc = _run_cli(sdc_t02_p4_starter_dir, ["--scenario", "fairness-violation"], tmp_path)
    assert proc.returncode == 1
    assert "fairness_eod_dpd" in proc.stdout


def test_scenario_5_shifted_distribution_psi_ks_drift_breach_rejected(
    sdc_t02_p4_pkg: Any, sdc_t02_p4_starter_dir: Path, tmp_path: Path
) -> None:
    rep = sdc_t02_p4_pkg.run_validation_pipeline(scenario="drift-breach", work_dir=tmp_path / "run_drift")
    assert rep.payload.decision == "BLOCKED"
    assert rep.payload.exit_code == 1
    assert rep.payload.drift_gate.passed is False
    assert rep.payload.drift_gate.max_psi >= 0.25
    assert rep.payload.drift_gate.min_ks_pvalue < 0.01
    assert "drift_psi_ks" in rep.payload.failing_gates

    proc = _run_cli(sdc_t02_p4_starter_dir, ["--scenario", "drift-breach"], tmp_path)
    assert proc.returncode == 1
    assert "drift_psi_ks" in proc.stdout


def test_pyproject_defines_pep735_and_cli_entrypoint(sdc_t02_p4_starter_dir: Path) -> None:
    pyproject_text = (sdc_t02_p4_starter_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in pyproject_text
    assert "[project.scripts]" in pyproject_text
    assert 'sdc-validate-model = "model_validation_pkg.cli:main"' in pyproject_text
