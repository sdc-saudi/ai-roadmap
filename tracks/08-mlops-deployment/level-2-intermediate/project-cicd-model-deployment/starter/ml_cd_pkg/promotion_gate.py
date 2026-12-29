"""Automated Champion-vs-Challenger promotion gate & instant MLflow @rollback helper."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score

from .contracts import FEATURE_NAMES, validate_training_frame
from .schemas import PromotionGateDecision
from .train_and_register import sha256_bytes


def _benchmark_onnx_version(
    onnx_path: Path,
    expected_sha256: str,
    golden_df: pd.DataFrame,
    benchmark_iters: int = 25,
) -> tuple[float, float]:
    """Verify ONNX SHA-256 digest and measure golden F1 and numpy.percentile p95 latency."""
    raw = onnx_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != expected_sha256:
        raise ValueError(f"ONNX SHA-256 mismatch: expected {expected_sha256[:12]}, got {actual_sha[:12]}")

    sess = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    x_gold = golden_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y_gold = golden_df["default_risk"].to_numpy(dtype=np.int64)

    outputs = sess.run(None, {input_name: x_gold})
    probs = np.asarray(outputs[1], dtype=np.float64)[:, 1]
    golden_f1 = float(f1_score(y_gold, (probs >= 0.5).astype(int)))

    single_row = x_gold[:1]
    latencies_ms: list[float] = []
    for _ in range(benchmark_iters):
        t0 = time.perf_counter()
        sess.run(None, {input_name: single_row})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = float(np.percentile(latencies_ms, 95))
    return golden_f1, p95_ms


def _get_version_by_alias_optional(client: MlflowClient, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def evaluate_and_promote_challenger(
    client: MlflowClient,
    model_name: str,
    golden_df: pd.DataFrame,
    *,
    approved_by: str = "ci-release-bot",
    min_f1: float = 0.78,
    max_f1_drop: float = 0.01,
    max_p95_ms: float = 15.0,
) -> PromotionGateDecision:
    """Compare @challenger vs @champion on golden F1, p95 latency, and schema before flipping @champion."""
    golden_clean = validate_training_frame(golden_df)
    challenger_mv = client.get_model_version_by_alias(model_name, "challenger")
    champion_mv = _get_version_by_alias_optional(client, model_name, "champion")

    c_tags = challenger_mv.tags or {}
    sig_inputs = json.loads(c_tags.get("signature_inputs", "[]"))
    schema_valid = sig_inputs == list(FEATURE_NAMES)
    prev_champ_ver = str(champion_mv.version) if champion_mv is not None else None

    if not schema_valid:
        client.set_model_version_tag(model_name, challenger_mv.version, "gate_status", "rejected_schema")
        return PromotionGateDecision(
            model_name=model_name,
            challenger_version=str(challenger_mv.version),
            previous_champion_version=prev_champ_ver,
            active_champion_version=prev_champ_ver,
            rollback_version=None,
            promoted=False,
            challenger_f1=0.0,
            champion_f1=None,
            challenger_p95_ms=0.0,
            max_p95_ms=max_p95_ms,
            schema_valid=False,
            reason="signature_schema_mismatch",
        )

    challenger_f1, challenger_p95 = _benchmark_onnx_version(
        Path(challenger_mv.source),
        c_tags.get("onnx_sha256", ""),
        golden_clean,
    )

    champion_f1: float | None = None
    if champion_mv is not None:
        champ_tags = champion_mv.tags or {}
        champion_f1, _ = _benchmark_onnx_version(
            Path(champion_mv.source),
            champ_tags.get("onnx_sha256", ""),
            golden_clean,
        )

    # Gate checks: absolute floor, non-regression vs @champion, and p95 latency SLA
    reject_reason: str | None = None
    if challenger_f1 < min_f1:
        reject_reason = f"f1_below_floor ({challenger_f1:.4f} < {min_f1:.4f})"
    elif champion_f1 is not None and challenger_f1 < (champion_f1 - max_f1_drop):
        reject_reason = f"f1_regression_vs_champion ({challenger_f1:.4f} < {champion_f1 - max_f1_drop:.4f})"
    elif challenger_p95 > max_p95_ms:
        reject_reason = f"p95_latency_breach ({challenger_p95:.3f}ms > {max_p95_ms:.3f}ms)"

    if reject_reason is not None:
        client.set_model_version_tag(model_name, challenger_mv.version, "gate_status", "rejected")
        client.set_model_version_tag(model_name, challenger_mv.version, "reject_reason", reject_reason)
        return PromotionGateDecision(
            model_name=model_name,
            challenger_version=str(challenger_mv.version),
            previous_champion_version=prev_champ_ver,
            active_champion_version=prev_champ_ver,
            rollback_version=None,
            promoted=False,
            challenger_f1=round(challenger_f1, 6),
            champion_f1=round(champion_f1, 6) if champion_f1 is not None else None,
            challenger_p95_ms=round(challenger_p95, 4),
            max_p95_ms=max_p95_ms,
            schema_valid=True,
            reason=reject_reason,
        )

    # Atomic promotion: preserve previous @champion as @rollback BEFORE flipping @champion
    rollback_ver: str | None = None
    if champion_mv is not None and str(champion_mv.version) != str(challenger_mv.version):
        client.set_registered_model_alias(model_name, "rollback", champion_mv.version)
        rollback_ver = str(champion_mv.version)

    client.set_model_version_tag(model_name, challenger_mv.version, "gate_status", "passed")
    client.set_model_version_tag(model_name, challenger_mv.version, "approved_by", approved_by)
    client.set_registered_model_alias(model_name, "champion", challenger_mv.version)

    return PromotionGateDecision(
        model_name=model_name,
        challenger_version=str(challenger_mv.version),
        previous_champion_version=prev_champ_ver,
        active_champion_version=str(challenger_mv.version),
        rollback_version=rollback_ver,
        promoted=True,
        challenger_f1=round(challenger_f1, 6),
        champion_f1=round(champion_f1, 6) if champion_f1 is not None else None,
        challenger_p95_ms=round(challenger_p95, 4),
        max_p95_ms=max_p95_ms,
        schema_valid=True,
        reason="promoted_to_champion",
    )


def instant_rollback_to_previous(
    client: MlflowClient,
    model_name: str,
    incident_id: str,
) -> dict[str, str]:
    """Repoint @champion back to @rollback immediately in MLflow 3.x Registry."""
    current_champ = client.get_model_version_by_alias(model_name, "champion")
    rollback_mv = client.get_model_version_by_alias(model_name, "rollback")
    client.set_registered_model_alias(model_name, "champion", rollback_mv.version)
    client.set_model_version_tag(model_name, rollback_mv.version, "restored_by_incident", incident_id)
    return {
        "model_name": model_name,
        "from_version": str(current_champ.version),
        "to_version": str(rollback_mv.version),
        "incident_id": incident_id,
    }
