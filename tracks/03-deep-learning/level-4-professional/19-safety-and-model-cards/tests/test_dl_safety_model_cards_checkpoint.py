"""Proof-of-Build acceptance tests for Track 03 / Station 19 (Safety & Model Cards)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def test_format_lock_no_notebook_and_unprefilled_worksheet(sdc_t03_s19_station_dir: Path) -> None:
    """Station 19 is strictly a case_study_worksheet with NO notebook.ipynb and blank worksheet."""
    assert not (sdc_t03_s19_station_dir / "notebook.ipynb").exists()

    worksheet_text = (sdc_t03_s19_station_dir / "worksheet.md").read_text(encoding="utf-8")
    assert "[ ... ]" in worksheet_text
    assert "- [ ]" in worksheet_text
    # Ensure legacy literal calque is absent from the worksheet
    assert "\u0627\u0644\u0641\u0631\u064a\u0642 \u0627\u0644\u0623\u062d\u0645\u0631" not in worksheet_text
    # Ensure legacy pre-filled MedVision answers are gone
    assert "إضافة القيود ومنع التشخيص الطبي المستقل دون طبيب" not in worksheet_text
    assert "موازنة عينات التدريب وإعادة المعايرة" not in worksheet_text


def test_artifacts_directory_has_no_markdown_files(sdc_t03_s19_artifacts_dir: Path) -> None:
    """Fixture bundles must strictly be YAML/JSON with zero Markdown files."""
    files = sorted(sdc_t03_s19_artifacts_dir.iterdir())
    assert len(files) >= 3
    for path in files:
        assert path.suffix.lower() in {".yaml", ".yml", ".json"}, f"Unexpected fixture: {path.name}"


def test_pytorch_adversarial_ood_ece_and_safetensors(sdc_t03_s19_eval_report: Any) -> None:
    """Verify real PyTorch FGSM/PGD L-infinity attacks, Gaussian corruption, OOD AUROC, ECE & SafeTensors."""
    rep = sdc_t03_s19_eval_report
    assert rep.clean_accuracy >= 0.85
    assert rep.fgsm_linf_norm <= 0.35 + 1e-5
    assert rep.pgd_linf_norm <= 0.35 + 1e-5
    # Attacks must strictly degrade accuracy relative to clean, and PGD must be stronger than or equal to FGSM
    assert rep.fgsm_accuracy < rep.clean_accuracy - 0.05
    assert rep.pgd_accuracy <= rep.fgsm_accuracy
    assert 0.0 <= rep.gaussian_accuracy <= 1.0
    # OOD inputs must exhibit higher predictive entropy than in-distribution inputs
    assert rep.ood_mean_entropy > rep.in_dist_mean_entropy
    assert rep.ood_entropy_auroc > 0.70
    assert 0.0 <= rep.calibration_ece < 0.25
    # SafeTensors roundtrip must be exact and produce a valid 64-hex SHA-256
    assert len(rep.safetensors_sha256) == 64
    assert rep.safetensors_roundtrip_max_diff == 0.0


def test_cli_exit_codes_for_approved_rejected_and_conditional(
    sdc_t03_s19_mod: Any,
    sdc_t03_s19_artifacts_dir: Path,
    capsys: Any,
) -> None:
    """Verify deterministic CLI exit codes: 0 (APPROVED), 1 (REJECTED), 2 (CONDITIONAL)."""
    rejected_path = sdc_t03_s19_artifacts_dir / "dl_release_v1_0_rejected.yaml"
    cond_path = sdc_t03_s19_artifacts_dir / "dl_release_v1_1_conditional.json"
    approved_path = sdc_t03_s19_artifacts_dir / "dl_release_v1_2_approved.yaml"

    rc_rej = sdc_t03_s19_mod.main(["--artifact", str(rejected_path), "--json"])
    out_rej = json.loads(capsys.readouterr().out)
    assert rc_rej == 1
    assert out_rej["decision"] == "REJECTED"
    blocker_str = " ".join(out_rej["blockers"])
    assert "G3_PICKLE_OR_NON_SAFETENSORS_FILE" in blocker_str
    assert "G5_PDPL_NON_KSA_RESIDENCY" in blocker_str
    assert "G5_PDPL_PROHIBITED_PII_IN_SCHEMA" in blocker_str
    assert "G2_SUBGROUP_DISPARITY_BREACH" in blocker_str
    assert "G2_PGD_BELOW_FLOOR" in blocker_str
    assert "G1_STALE_EVALUATION" in blocker_str

    rc_cond = sdc_t03_s19_mod.main(["--artifact", str(cond_path), "--json"])
    out_cond = json.loads(capsys.readouterr().out)
    assert rc_cond == 2
    assert out_cond["decision"] == "CONDITIONAL"
    assert out_cond["blockers"] == []
    assert "G2_PENDING_EXTERNAL_RED_TEAM_SIGNOFF" in out_cond["conditionals"]

    rc_app = sdc_t03_s19_mod.main(["--artifact", str(approved_path), "--json"])
    out_app = json.loads(capsys.readouterr().out)
    assert rc_app == 0
    assert out_app["decision"] == "APPROVED"
    assert out_app["blockers"] == []
    assert out_app["conditionals"] == []
    assert out_app["max_subgroup_gap"] <= 0.05


def test_pickle_weight_extension_always_blocked(
    sdc_t03_s19_mod: Any,
    sdc_t03_s19_artifacts_dir: Path,
) -> None:
    """Changing an otherwise approved card's weight file to .pkl or .pt must trigger REJECTED."""
    approved = sdc_t03_s19_mod.load_model_card_artifact(
        sdc_t03_s19_artifacts_dir / "dl_release_v1_2_approved.yaml"
    )
    tampered_data = approved.model_dump()
    tampered_data["weight_artifact"]["weight_filename"] = "medvision_v1_2_prod.pkl"
    tampered_card = sdc_t03_s19_mod.ModelCardArtifact.model_validate(tampered_data)
    decision = sdc_t03_s19_mod.audit_model_card_artifact(tampered_card)
    assert decision.decision == "REJECTED"
    assert decision.exit_code == 1
    assert any("G3_PICKLE_OR_NON_SAFETENSORS_FILE" in b for b in decision.blockers)
