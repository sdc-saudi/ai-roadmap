"""Proof-of-Build acceptance tests for Track 03 / Level 1 Capstone (Train & Compare Basic Neural Nets)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

torch.set_num_threads(1)


def test_zero_r_squared_radial_leakage_cheat(sdc_t03_p1_pkg: Any, sdc_t03_p1_report: Any) -> None:
    bundle = sdc_t03_p1_pkg.make_nonlinear_rings_bundle(n_per_class=140, seed=42)
    for split_ds in (bundle.train, bundle.val, bundle.locked_test):
        audit = sdc_t03_p1_pkg.verify_no_radial_leakage(split_ds.features, bundle.feature_names)
        assert audit["has_banned_feature_name"] is False
        assert audit["max_abs_corr_with_r_squared"] < 0.25
        assert audit["leakage_free"] is True

    assert sdc_t03_p1_report.leakage_audit_passed is True
    assert sdc_t03_p1_report.max_abs_corr_with_r_squared < 0.25


def test_matched_parameter_budgets_and_overfit_one_batch_gate(sdc_t03_p1_report: Any) -> None:
    # Mandatory overfit-one-batch sanity check must pass (< 0.05 loss)
    ov = sdc_t03_p1_report.overfit_sanity
    assert ov.passed is True
    assert ov.final_loss < 0.05
    assert ov.final_acc >= 0.99

    by_name = {entry.model_name: entry for entry in sdc_t03_p1_report.results}
    assert set(by_name) == {"LinearBaseline", "ReLUMLP", "ResidualSiLUMLP"}

    # ReLUMLP and ResidualSiLUMLP must operate under tightly matched parameter budgets (< 10% diff)
    p_relu = by_name["ReLUMLP"].num_params
    p_res = by_name["ResidualSiLUMLP"].num_params
    rel_diff = abs(p_relu - p_res) / max(p_relu, p_res)
    assert rel_diff < 0.10, f"Parameter budgets not matched: ReLUMLP={p_relu} vs ResidualSiLUMLP={p_res}"


def test_nonlinear_mlps_beat_linear_baseline_on_locked_test(sdc_t03_p1_report: Any) -> None:
    by_name = {entry.model_name: entry for entry in sdc_t03_p1_report.results}
    lin = by_name["LinearBaseline"]
    relu = by_name["ReLUMLP"]
    res = by_name["ResidualSiLUMLP"]

    # Without r^2 leakage, linear baseline is fundamentally bounded near chance on concentric rings
    assert lin.locked_test_acc < 0.55, f"LinearBaseline suspiciously high ({lin.locked_test_acc}); check for r^2 leak!"
    # Both nonlinear PyTorch MLPs clearly crush the linear baseline on locked test
    assert relu.locked_test_acc >= 0.85, f"ReLUMLP locked_test_acc too low: {relu.locked_test_acc}"
    assert res.locked_test_acc >= 0.85, f"ResidualSiLUMLP locked_test_acc too low: {res.locked_test_acc}"
    assert relu.locked_test_acc - lin.locked_test_acc >= 0.30
    assert res.locked_test_acc - lin.locked_test_acc >= 0.30
    assert sdc_t03_p1_report.winner_by_val_loss in {"ReLUMLP", "ResidualSiLUMLP"}


def test_safetensors_checkpoint_sha256_and_exact_logit_reload(
    sdc_t03_p1_pkg: Any,
    sdc_t03_p1_ckpt_dir: Path,
    sdc_t03_p1_report: Any,
) -> None:
    bundle = sdc_t03_p1_pkg.make_nonlinear_rings_bundle(n_per_class=140, seed=42)
    probe_x = bundle.locked_test.features[:16]

    for entry in sdc_t03_p1_report.results:
        ckpt_file = sdc_t03_p1_ckpt_dir / entry.checkpoint.filename
        assert ckpt_file.is_file()
        assert entry.checkpoint.logit_reload_exact is True
        assert sdc_t03_p1_pkg.compute_file_sha256(ckpt_file) == entry.checkpoint.sha256

    # Explicitly reload ResidualSiLUMLP twice from disk and verify exact torch.allclose logits
    res_entry = next(e for e in sdc_t03_p1_report.results if e.model_name == "ResidualSiLUMLP")
    res_path = sdc_t03_p1_ckpt_dir / res_entry.checkpoint.filename

    m1 = sdc_t03_p1_pkg.ResidualSiLUMLP(in_dim=4, hidden_dim=34, num_classes=3, dropout_p=0.10)
    m2 = sdc_t03_p1_pkg.ResidualSiLUMLP(in_dim=4, hidden_dim=34, num_classes=3, dropout_p=0.10)
    m1.load_state_dict(load_file(str(res_path), device="cpu"))
    m2.load_state_dict(load_file(str(res_path), device="cpu"))
    m1.eval()
    m2.eval()
    with torch.inference_mode():
        out1 = m1(probe_x)
        out2 = m2(probe_x)
    assert torch.allclose(out1, out2, atol=1e-7, rtol=1e-6)


def test_pydantic_report_serialization_and_starter_pyproject(
    sdc_t03_p1_pkg: Any,
    sdc_t03_p1_starter_dir: Path,
    sdc_t03_p1_report: Any,
) -> None:
    payload = sdc_t03_p1_report.model_dump_json()
    parsed = sdc_t03_p1_pkg.NeuralBenchmarkReport.model_validate_json(payload)
    assert parsed.winner_by_val_loss == sdc_t03_p1_report.winner_by_val_loss
    assert len(parsed.results) == 3

    pyproject_text = (sdc_t03_p1_starter_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in pyproject_text
    assert "safetensors" in pyproject_text
    assert not (sdc_t03_p1_starter_dir / "compare_nets.py").exists()
