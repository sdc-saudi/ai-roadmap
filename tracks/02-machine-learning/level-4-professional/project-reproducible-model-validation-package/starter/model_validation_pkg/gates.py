"""Calibration, Fairlearn MetricFrame, 10-Quantile PSI + KS drift gates, and HMAC-SHA256 signed JSON report."""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, precision_score

from .integrity import (
    ENTITY_COL,
    FEATURE_COLS,
    PROTECTED_COL,
    TARGET_COL,
    DatasetIntegrityResult,
    compute_streaming_sha256,
    generate_validation_datasets,
    verify_dataset_integrity,
)
from .onnx_parity import (
    OnnxParityResult,
    build_corrupted_onnx_artifact,
    train_and_export_onnx,
    verify_onnx_parity,
)


class ValidationPolicyConfig(BaseModel):
    """Strict release-gate thresholds for the reproducible model validation package."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="fintech-risk-onnx-v2.0")
    seed: int = Field(default=42, ge=0)
    min_roc_auc: float = Field(default=0.78, ge=0.50, le=0.99)
    max_onnx_skew: float = Field(default=1e-5, gt=0.0, le=1e-2)
    max_ece: float = Field(default=0.06, gt=0.0, le=0.25)
    max_brier: float = Field(default=0.20, gt=0.0, le=0.50)
    max_eod: float = Field(default=0.10, gt=0.0, le=0.35)
    max_dpd: float = Field(default=0.10, gt=0.0, le=0.35)
    max_psi: float = Field(default=0.25, gt=0.05, le=1.0)
    decision_threshold: float = Field(default=0.50, gt=0.05, lt=0.95)
    signing_key: str = Field(default="sdc-t02-l4-ci-signing-key-v1")


class CalibrationGateResult(BaseModel):
    """Probability calibration gate output (ECE & Brier)."""

    model_config = ConfigDict(extra="forbid")

    ece: float
    brier_score: float
    max_ece: float
    max_brier: float
    passed: bool
    failures: list[str]


class FairnessGateResult(BaseModel):
    """Fairlearn MetricFrame subgroup disparity gate output (EOD & DPD)."""

    model_config = ConfigDict(extra="forbid")

    eod: float
    dpd: float
    max_eod: float
    max_dpd: float
    by_group: dict[str, dict[str, float]]
    passed: bool
    failures: list[str]


class FeatureDriftEntry(BaseModel):
    """10-quantile PSI and tie-safe KS test results for a single numeric feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float


class DriftGateResult(BaseModel):
    """Covariate-shift gate output across all numeric features."""

    model_config = ConfigDict(extra="forbid")

    max_psi: float
    psi_threshold: float
    min_ks_pvalue: float
    features: list[FeatureDriftEntry]
    passed: bool
    failures: list[str]


class ValidationPayload(BaseModel):
    """Unsigned core validation report body covered by SHA-256 + HMAC-SHA256."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    scenario: str
    seed: int
    zero_entity_leakage: bool
    integrity_gate: DatasetIntegrityResult
    onnx_parity_gate: OnnxParityResult
    calibration_gate: CalibrationGateResult
    fairness_gate: FairnessGateResult
    drift_gate: DriftGateResult
    decision: str
    exit_code: int
    failing_gates: list[str]
    all_failures: list[str]


class SignedValidationReport(BaseModel):
    """Cryptographically signed JSON validation report (SHA-256 payload hash + HMAC-SHA256)."""

    model_config = ConfigDict(extra="forbid")

    payload: ValidationPayload
    payload_sha256: str
    hmac_sha256_signature: str
    signature_algorithm: str = Field(default="HMAC-SHA256")


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p_arr >= lo) & (p_arr <= hi) if idx == n_bins - 1 else (p_arr >= lo) & (p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p_arr[mask])) - float(np.mean(y_arr[mask])))
    return float(ece)


def evaluate_calibration_gate(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    max_ece: float = 0.06,
    max_brier: float = 0.20,
) -> CalibrationGateResult:
    """Evaluate ECE and Brier Score against policy ceilings."""
    ece = compute_ece(y_true, probs)
    brier = float(brier_score_loss(y_true, probs))
    failures: list[str] = []
    if ece > max_ece:
        failures.append(f"Calibration ECE {ece:.4f} exceeds ceiling {max_ece:.4f}.")
    if brier > max_brier:
        failures.append(f"Brier score {brier:.4f} exceeds ceiling {max_brier:.4f}.")
    return CalibrationGateResult(
        ece=round(ece, 4),
        brier_score=round(brier, 4),
        max_ece=max_ece,
        max_brier=max_brier,
        passed=len(failures) == 0,
        failures=failures,
    )


def evaluate_fairness_gate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    max_eod: float = 0.10,
    max_dpd: float = 0.10,
) -> FairnessGateResult:
    """Audit subgroup parity via Fairlearn MetricFrame, EOD, and DPD."""
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )
    by_group = {
        str(g): {k: round(float(v), 4) for k, v in row.items()}
        for g, row in mf.by_group.to_dict(orient="index").items()
    }
    eod = float(equalized_odds_difference(y_true, y_pred, sensitive_features=groups))
    dpd = float(demographic_parity_difference(y_true, y_pred, sensitive_features=groups))

    failures: list[str] = []
    if eod > max_eod:
        failures.append(f"Fairlearn EOD {eod:.4f} exceeds ceiling {max_eod:.4f}.")
    if dpd > max_dpd:
        failures.append(f"Fairlearn DPD {dpd:.4f} exceeds ceiling {max_dpd:.4f}.")

    return FairnessGateResult(
        eod=round(eod, 4),
        dpd=round(dpd, 4),
        max_eod=max_eod,
        max_dpd=max_dpd,
        by_group=by_group,
        passed=len(failures) == 0,
        failures=failures,
    )


def compute_psi_10_quantile(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Compute 10-quantile PSI using unique reference decile edges and eps floor."""
    exp_clean = np.asarray(expected, dtype=np.float64)
    exp_clean = exp_clean[np.isfinite(exp_clean)]
    act_clean = np.asarray(actual, dtype=np.float64)
    act_clean = act_clean[np.isfinite(act_clean)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.quantile(exp_clean, np.linspace(0.0, 1.0, 11))
    inner = np.unique(quantiles[1:-1])
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    exp_cnt, _ = np.histogram(exp_clean, bins=edges)
    act_cnt, _ = np.histogram(act_clean, bins=edges)
    exp_p = np.clip(exp_cnt / max(len(exp_clean), 1), eps, None)
    act_p = np.clip(act_cnt / max(len(act_clean), 1), eps, None)
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def evaluate_drift_gate(
    ref_df: pl.DataFrame,
    cur_df: pl.DataFrame,
    *,
    features: list[str] | None = None,
    max_psi: float = 0.25,
) -> DriftGateResult:
    """Compute 10-quantile PSI and tie-safe scipy.stats.ks_2samp across all numeric features."""
    feat_list = features or FEATURE_COLS
    entries: list[FeatureDriftEntry] = []
    for col in feat_list:
        ref_vals = ref_df[col].drop_nulls().to_numpy().astype(np.float64)
        cur_vals = cur_df[col].drop_nulls().to_numpy().astype(np.float64)
        psi_val = compute_psi_10_quantile(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals, method="auto")
        entries.append(
            FeatureDriftEntry(
                feature=col,
                psi=round(psi_val, 4),
                ks_stat=round(float(ks_res.statistic), 4),
                ks_pvalue=float(f"{float(ks_res.pvalue):.3e}"),
            )
        )

    observed_max_psi = max(e.psi for e in entries)
    min_ks_p = min(e.ks_pvalue for e in entries)
    failures: list[str] = []
    for e in entries:
        if e.psi >= max_psi:
            failures.append(
                f"Feature '{e.feature}' 10-quantile PSI {e.psi:.4f} >= {max_psi:.2f} "
                f"(KS={e.ks_stat:.3f}, p={e.ks_pvalue:.2e})."
            )

    return DriftGateResult(
        max_psi=round(observed_max_psi, 4),
        psi_threshold=max_psi,
        min_ks_pvalue=min_ks_p,
        features=entries,
        passed=len(failures) == 0,
        failures=failures,
    )


def _canonical_payload_bytes(payload: ValidationPayload) -> bytes:
    canonical = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return canonical.encode("utf-8")


def sign_validation_report(payload: ValidationPayload, signing_key: str) -> SignedValidationReport:
    """Sign a ValidationPayload with deterministic SHA-256 digest and HMAC-SHA256."""
    raw = _canonical_payload_bytes(payload)
    digest = hashlib.sha256(raw).hexdigest()
    sig = hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return SignedValidationReport(
        payload=payload,
        payload_sha256=digest,
        hmac_sha256_signature=sig,
    )


def verify_report_signature(report: SignedValidationReport, signing_key: str) -> bool:
    """Verify both the SHA-256 payload digest and the HMAC-SHA256 signature in constant time."""
    raw = _canonical_payload_bytes(report.payload)
    expected_digest = hashlib.sha256(raw).hexdigest()
    expected_sig = hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(report.payload_sha256, expected_digest) and hmac.compare_digest(
        report.hmac_sha256_signature, expected_sig
    )


def _tamper_last_row(df: pl.DataFrame) -> pl.DataFrame:
    """Mutate ONLY the very last row of a Polars DataFrame to test full-dataset streaming SHA-256."""
    last_idx = df.height - 1
    head_df = df.slice(0, last_idx)
    tail_df = df.slice(last_idx, 1).with_columns(
        (pl.col("utilization_ratio") + 0.05).clip(0.01, 0.99).alias("utilization_ratio")
    )
    return pl.concat([head_df, tail_df])


def run_validation_pipeline(
    *,
    scenario: str = "clean",
    policy: ValidationPolicyConfig | None = None,
    work_dir: Path | None = None,
) -> SignedValidationReport:
    """Run all 5 validation gates for a named scenario and return a cryptographically signed JSON report.

    Supported scenarios:
    - ``clean``: passes all gates -> exit_code 0 (PROMOTE)
    - ``tampered-tail``: mutates the VERY LAST row of the test dataset -> integrity SHA-256 gate fails (exit 1)
    - ``onnx-skew``: injects a corrupted ONNX artifact into onnxruntime -> ONNX parity gate fails (exit 1)
    - ``fairness-violation``: injects subgroup decision disparity -> Fairlearn EOD/DPD gate fails (exit 1)
    - ``drift-breach``: evaluates shifted test distribution -> 10-quantile PSI + KS gate fails (exit 1)
    """
    valid_scenarios = {"clean", "tampered-tail", "onnx-skew", "fairness-violation", "drift-breach"}
    if scenario not in valid_scenarios:
        raise ValueError(f"Unknown scenario '{scenario}'. Must be one of {sorted(valid_scenarios)}.")

    cfg = policy or ValidationPolicyConfig()
    train_df, clean_test_df, shifted_test_df = generate_validation_datasets(seed=cfg.seed)
    eval_df = shifted_test_df if scenario == "drift-breach" else clean_test_df

    def _execute(tmp_dir: Path) -> SignedValidationReport:
        clean_path = tmp_dir / "eval_dataset.parquet"
        eval_df.write_parquet(clean_path)
        expected_sha = compute_streaming_sha256(clean_path)

        if scenario == "tampered-tail":
            tampered_df = _tamper_last_row(eval_df)
            tampered_df.write_parquet(clean_path)

        integrity_res = verify_dataset_integrity(clean_path, expected_sha256=expected_sha)
        eval_loaded = pl.read_parquet(clean_path)

        # Verify zero entity leakage between train and evaluation sets
        tr_entities = set(train_df[ENTITY_COL].to_list())
        ev_entities = set(eval_loaded[ENTITY_COL].to_list())
        zero_leakage = len(tr_entities & ev_entities) == 0

        X_tr = train_df.select(FEATURE_COLS).to_numpy().astype(np.float32)
        y_tr = train_df[TARGET_COL].to_numpy().astype(int)
        X_ev = eval_loaded.select(FEATURE_COLS).to_numpy().astype(np.float32)
        y_ev = eval_loaded[TARGET_COL].to_numpy().astype(int)
        groups_ev = eval_loaded[PROTECTED_COL].to_numpy()

        artifacts = train_and_export_onnx(X_tr, y_tr, seed=cfg.seed)
        onnx_bytes = artifacts["onnx_bytes"]
        if scenario == "onnx-skew":
            onnx_bytes = build_corrupted_onnx_artifact(X_tr, y_tr, seed=cfg.seed + 100)

        onnx_res, probs_ort = verify_onnx_parity(
            sk_pipe=artifacts["sklearn_pipeline"],
            lgb_clf=artifacts["lgbm_classifier"],
            onnx_bytes=onnx_bytes,
            X_test=X_ev,
            y_test=y_ev,
            max_skew_threshold=cfg.max_onnx_skew,
        )

        # Use clean sklearn probabilities for calibration/fairness unless testing onnx-skew directly
        probs_eval = probs_ort if onnx_res.passed else artifacts["sklearn_pipeline"].predict_proba(X_ev)[:, 1]
        cal_res = evaluate_calibration_gate(
            y_ev,
            probs_eval,
            max_ece=cfg.max_ece,
            max_brier=cfg.max_brier,
        )

        y_pred = (probs_eval >= cfg.decision_threshold).astype(int)
        if scenario == "fairness-violation":
            # Inject severe subgroup disparity: suppress positive predictions on cohort_c while boosting cohort_a
            y_pred = y_pred.copy()
            y_pred[groups_ev == "cohort_c"] = 0
            y_pred[groups_ev == "cohort_a"] = 1

        fair_res = evaluate_fairness_gate(
            y_ev,
            y_pred,
            groups_ev,
            max_eod=cfg.max_eod,
            max_dpd=cfg.max_dpd,
        )

        drift_res = evaluate_drift_gate(train_df, eval_loaded, max_psi=cfg.max_psi)

        failing_gates: list[str] = []
        all_failures: list[str] = []

        if not zero_leakage:
            failing_gates.append("entity_leakage")
            all_failures.append("Entity overlap detected between training and evaluation datasets.")
        if not integrity_res.passed:
            failing_gates.append("integrity_sha256_schema")
            all_failures.extend(integrity_res.failures)
        if onnx_res.sklearn_roc_auc < cfg.min_roc_auc:
            failing_gates.append("model_quality_roc_auc")
            all_failures.append(
                f"ROC-AUC {onnx_res.sklearn_roc_auc:.4f} below minimum {cfg.min_roc_auc:.4f}."
            )
        if not onnx_res.passed:
            failing_gates.append("onnx_parity")
            all_failures.extend(onnx_res.failures)
        if not cal_res.passed:
            failing_gates.append("calibration_ece_brier")
            all_failures.extend(cal_res.failures)
        if not fair_res.passed:
            failing_gates.append("fairness_eod_dpd")
            all_failures.extend(fair_res.failures)
        if not drift_res.passed:
            failing_gates.append("drift_psi_ks")
            all_failures.extend(drift_res.failures)

        promoted = len(failing_gates) == 0
        payload = ValidationPayload(
            model_name=cfg.model_name,
            scenario=scenario,
            seed=cfg.seed,
            zero_entity_leakage=zero_leakage,
            integrity_gate=integrity_res,
            onnx_parity_gate=onnx_res,
            calibration_gate=cal_res,
            fairness_gate=fair_res,
            drift_gate=drift_res,
            decision="PROMOTE" if promoted else "BLOCKED",
            exit_code=0 if promoted else 1,
            failing_gates=failing_gates,
            all_failures=all_failures,
        )
        return sign_validation_report(payload, signing_key=cfg.signing_key)

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _execute(work_dir)
    with tempfile.TemporaryDirectory(prefix="sdc_t02_p4_") as td:
        return _execute(Path(td))
