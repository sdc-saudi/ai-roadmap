"""Proof-of-Build tests for Track 06 / Station 19 — Vision Privacy, De-Pixelation,
Subgroup Disparity, C2PA Provenance, EU AI Act Biometric Risk & Un-Prefilled Worksheet.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np
import pytest

cv2.setNumThreads(1)

STATION_DIR = Path(__file__).resolve().parent.parent
AUDITOR_PATH = STATION_DIR / "examples" / "vision_privacy_auditor.py"


@pytest.fixture(scope="module")
def s19_mod() -> Any:
    spec = importlib.util.spec_from_file_location("sdc_t06_s19_auditor", AUDITOR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_case_study_format_has_no_notebook_and_unprefilled_worksheet() -> None:
    """Station 19 is a case_study_worksheet: no notebook.ipynb, and worksheet.md is 100% un-prefilled."""
    assert not (STATION_DIR / "notebook.ipynb").exists(), "case_study_worksheet MUST NOT have notebook.ipynb"
    ws_path = STATION_DIR / "worksheet.md"
    assert ws_path.is_file()
    ws_text = ws_path.read_text(encoding="utf-8")

    # Zero pre-checked boxes, abundant blank placeholders & unchecked boxes
    assert re.search(r"- \[[xX]\]", ws_text) is None, "worksheet.md must not contain pre-checked [x] items"
    assert len(re.findall(r"- \[ \]", ws_text)) >= 6
    assert ws_text.count("[ ... ]") >= 25
    assert "pixelate_box" not in ws_text, "Legacy pre-filled remediation answer must not appear in worksheet.md"


def test_real_cv2_localization_no_gt_cheating_and_depixelation_irreversibility(s19_mod: Any) -> None:
    """Prove cv2 detector reads actual pixels (misses dim PII when uncalibrated) and 8x8 pixelation leaks ID."""
    frames = s19_mod.synthesize_cctv_privacy_stream(num_frames=8, seed=42)

    # Zero-cheating proof: a blank frame yields 0 detections
    blank = np.full((160, 240, 3), (44, 52, 64), dtype=np.uint8)
    assert s19_mod.detect_pii_regions_cv2(blank, mode="calibrated") == []

    # Uncalibrated detector genuinely misses low-light/shadowed PII regions -> false-negative leaks!
    uncal = s19_mod.audit_redaction_and_depixelation(
        frames, detector_mode="uncalibrated", redaction_method="solid_fill", seed=42
    )
    assert uncal.missed_pii_false_negatives >= 3
    assert uncal.redaction_recall < 0.85

    # Calibrated CLAHE+Sobel+YCrCb detector achieves 100% recall, yet naive 8x8 pixelation leaks identity!
    naive_8x8 = s19_mod.audit_redaction_and_depixelation(
        frames, detector_mode="calibrated", redaction_method="naive_pixelation_8x8", seed=42
    )
    assert naive_8x8.redaction_recall >= 0.95
    assert naive_8x8.missed_pii_false_negatives == 0
    assert naive_8x8.reid_top1_attack_accuracy >= 0.75
    assert naive_8x8.mean_max_template_ncc >= 0.80
    assert naive_8x8.irreversible_under_depixelation is False

    # Solid fill and heavy Gaussian blur + stochastic noise defeat template re-identification
    solid = s19_mod.audit_redaction_and_depixelation(
        frames, detector_mode="calibrated", redaction_method="solid_fill", seed=42
    )
    heavy = s19_mod.audit_redaction_and_depixelation(
        frames, detector_mode="calibrated", redaction_method="heavy_blur_plus_noise", seed=42
    )
    assert solid.redaction_recall >= 0.95 and solid.irreversible_under_depixelation is True
    assert solid.reid_top1_attack_accuracy <= 0.15 and solid.mean_max_template_ncc <= 0.15
    assert heavy.redaction_recall >= 0.95 and heavy.irreversible_under_depixelation is True
    assert heavy.reid_top1_attack_accuracy <= 0.25 and heavy.mean_max_template_ncc <= 0.30


def test_subgroup_disparity_c2pa_tamper_and_eu_ai_act_classifier(s19_mod: Any) -> None:
    """Verify subgroup TPR/FPR disparity reduction, C2PA SHA-256/HMAC tamper detection, and EU AI Act tiers."""
    biased = s19_mod.run_subgroup_disparity_audit(calibrated=False, seed=42)
    fair = s19_mod.run_subgroup_disparity_audit(calibrated=True, seed=42)
    assert biased.parity_gate_passed is False
    assert biased.tpr_disparity_gap > 0.25
    assert fair.parity_gate_passed is True
    assert fair.worst_group_tpr >= 0.85
    assert fair.tpr_disparity_gap <= 0.12
    assert fair.fpr_disparity_gap <= 0.10

    # C2PA valid vs byte-tampered asset
    payload = b"synthetic-cctv-frame-bytes-for-c2pa-sha256-binding"
    manifest = s19_mod.build_c2pa_manifest(payload)
    valid_c2pa = s19_mod.verify_c2pa_provenance_manifest(payload, manifest)
    assert valid_c2pa.provenance_gate_passed is True

    tampered_c2pa = s19_mod.verify_c2pa_provenance_manifest(payload + b"!", manifest)
    assert tampered_c2pa.hard_binding_verified is False
    assert tampered_c2pa.provenance_gate_passed is False

    # EU AI Act risk tiers
    prohibited = s19_mod.classify_eu_ai_act_biometric_risk(untargeted_facial_scraping=True)
    high_risk = s19_mod.classify_eu_ai_act_biometric_risk(remote_biometric_identification=True)
    limited = s19_mod.classify_eu_ai_act_biometric_risk(
        remote_biometric_identification=False, synthetic_content_generated=True
    )
    assert prohibited.risk_tier == "prohibited_article_5" and prohibited.prohibited_violation is True
    assert high_risk.risk_tier == "high_risk_annex_iii" and high_risk.prohibited_violation is False
    assert limited.risk_tier == "limited_risk_article_50" and limited.prohibited_violation is False


def test_cli_pydantic_json_and_exit_codes(s19_mod: Any, tmp_path: Path) -> None:
    """Verify CLI returns exit 0 for compliant PDPL profile and exit 1 for draft/prohibited profiles."""
    approved_json = tmp_path / "v2_approved.json"
    blocked_json = tmp_path / "v1_blocked.json"
    prohibited_json = tmp_path / "prohibited.json"

    rc_ok = s19_mod.main(["--profile", "mallvision_v2_prod", "--out-json", str(approved_json)])
    rc_draft = s19_mod.main(["--profile", "mallvision_v1_draft", "--out-json", str(blocked_json)])
    rc_proh = s19_mod.main(["--profile", "scraped_face_db_prohibited", "--out-json", str(prohibited_json)])

    assert rc_ok == 0
    assert rc_draft == 1
    assert rc_proh == 1

    ok_data = json.loads(approved_json.read_text(encoding="utf-8"))
    draft_data = json.loads(blocked_json.read_text(encoding="utf-8"))
    proh_data = json.loads(prohibited_json.read_text(encoding="utf-8"))

    assert ok_data["decision"] == "APPROVED" and ok_data["blocking_reasons"] == []
    assert draft_data["decision"] == "BLOCKED" and len(draft_data["blocking_reasons"]) >= 5
    assert proh_data["decision"] == "BLOCKED"
    assert "EU_AI_ACT_ART5_PROHIBITED_BIOMETRIC_PRACTICE" in proh_data["blocking_reasons"]
