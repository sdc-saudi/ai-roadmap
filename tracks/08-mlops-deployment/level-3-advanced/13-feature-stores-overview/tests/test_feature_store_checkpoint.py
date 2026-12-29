"""Proof-of-Build checkpoint tests for Track 08 / Station 13 (Dual Offline/Online Feature Store)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


def test_sdc_t08_s13_asof_join_prevents_future_leakage(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    df = sdc_t08_s13_lab_result["asof_train"]
    # U-101 at label_ts=300 MUST see spend_7d=150.0 (from t=100), NOT 980.0 (from future t=500)!
    row_u101 = df[df["entity_id"] == "U-101"].iloc[0]
    row_u102 = df[df["entity_id"] == "U-102"].iloc[0]
    row_u103 = df[df["entity_id"] == "U-103"].iloc[0]

    assert row_u101["spend_7d"] == 150.0
    assert row_u101["spend_7d_ts"] == 100
    assert row_u101["tx_count_24h"] == 3.0
    assert row_u102["spend_7d"] == 85.0
    assert row_u103["spend_7d"] == 210.0


def test_sdc_t08_s13_quantitative_leakage_audit_proves_naive_join_leaks_and_asof_zero(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    audit = sdc_t08_s13_lab_result["leakage_audit"]
    assert audit.total_label_rows == 3
    assert audit.naive_leaky_rows == 2
    assert audit.naive_leakage_rate == pytest.approx(2 / 3, abs=1e-3)
    assert audit.asof_leaky_rows == 0
    assert audit.asof_leakage_rate == 0.0
    assert audit.max_future_leak_seconds == 220  # U-102 event_ts=520 vs label_ts=300
    assert audit.mean_abs_value_distortion > 400.0


def test_sdc_t08_s13_sqlite_online_composite_index_created_and_used_in_query_plan(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    plan = sdc_t08_s13_lab_result["query_plan"]
    assert any("idx_online_entity_feature_ts" in step for step in plan)
    assert not any("SCAN" in step.upper() for step in plan)

    store = sdc_t08_s13_lab_result["store"]
    conn = sqlite3.connect(str(store.sqlite_path))
    try:
        idx_names = [
            row[1] for row in conn.execute("PRAGMA index_list('online_features')").fetchall()
        ]
    finally:
        conn.close()
    assert "idx_online_entity_feature_ts" in idx_names


def test_sdc_t08_s13_online_ttl_freshness_and_staleness_boundaries(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    fresh = sdc_t08_s13_lab_result["online_fresh"]
    # At now_ts=550: spend_7d event_ts=500 (age=50 <= ttl=600 -> fresh), tx_count_24h event_ts=200 (age=350 > ttl=300 -> stale)
    assert fresh["spend_7d"].value == 980.0
    assert fresh["spend_7d"].stale is False
    assert fresh["spend_7d"].age_seconds == 50
    assert fresh["tx_count_24h"].value == 3.0
    assert fresh["tx_count_24h"].stale is True
    assert fresh["tx_count_24h"].age_seconds == 350


def test_sdc_t08_s13_online_stale_fallback_defaults_preserve_stale_flag(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    fb = sdc_t08_s13_lab_result["online_stale_fallback"]
    assert fb["spend_7d"].stale is True
    assert fb["spend_7d"].used_fallback is True
    assert fb["spend_7d"].value == 100.0
    assert fb["tx_count_24h"].stale is True
    assert fb["tx_count_24h"].used_fallback is True
    assert fb["tx_count_24h"].value == 1.0


def test_sdc_t08_s13_offline_online_parity_passes_when_synced(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    clean = sdc_t08_s13_lab_result["parity_clean"]
    assert clean.passed is True
    assert clean.checked_pairs == 6
    assert clean.max_abs_diff == 0.0
    assert clean.mismatches == []


def test_sdc_t08_s13_offline_online_parity_catches_transform_unit_skew(
    sdc_t08_s13_lab_result: dict[str, Any],
) -> None:
    skewed = sdc_t08_s13_lab_result["parity_skewed"]
    assert skewed.passed is False
    assert len(skewed.mismatches) == 1
    mm = skewed.mismatches[0]
    assert mm.entity_id == "U-101"
    assert mm.feature_name == "spend_7d"
    assert mm.offline_value == 980.0
    assert mm.online_value == 3675.0
    assert mm.reason == "value_transform_skew"


def test_sdc_t08_s13_out_of_order_event_ingestion_handled_by_asof_join(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "ooo")
    # Ingest events out of chronological order
    events = pd.DataFrame(
        [
            {"entity_id": "E-1", "feature_name": "score", "feature_value": 90.0, "event_ts": 400},
            {"entity_id": "E-1", "feature_name": "score", "feature_value": 10.0, "event_ts": 100},
            {"entity_id": "E-1", "feature_name": "score", "feature_value": 50.0, "event_ts": 250},
        ]
    )
    fs.ingest_offline_events(events)
    labels = pd.DataFrame(
        [
            {"entity_id": "E-1", "label_ts": 250, "target": 1},  # exact match t=250
            {"entity_id": "E-1", "label_ts": 399, "target": 0},  # strictly before t=400
            {"entity_id": "E-1", "label_ts": 50, "target": 0},   # before any feature exists -> NaN
        ]
    )
    out = fs.build_point_in_time_training_set_asof(labels, ["score"])
    assert out.loc[0, "score"] == 50.0
    assert out.loc[1, "score"] == 50.0
    assert pd.isna(out.loc[2, "score"])


def test_sdc_t08_s13_missing_entity_online_lookup_and_fallback(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "missing_ent")
    fs.register_feature(
        sdc_t08_s13_mod.FeatureDefinition(name="spend_7d", ttl_seconds=600, default_value=42.0)
    )
    no_fb = fs.get_online_features("UNKNOWN", ["spend_7d"], now_ts=1000, use_fallback_defaults=False)
    assert no_fb["spend_7d"].value is None
    assert no_fb["spend_7d"].stale is True
    assert no_fb["spend_7d"].used_fallback is False

    with_fb = fs.get_online_features("UNKNOWN", ["spend_7d"], now_ts=1000, use_fallback_defaults=True)
    assert with_fb["spend_7d"].value == 42.0
    assert with_fb["spend_7d"].stale is True
    assert with_fb["spend_7d"].used_fallback is True


def test_sdc_t08_s13_future_timestamp_online_feature_flagged_stale(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "clock_skew")
    fs.register_feature(
        sdc_t08_s13_mod.FeatureDefinition(name="spend_7d", ttl_seconds=600, default_value=0.0)
    )
    fs.inject_online_serving_skew("E-CLOCK", "spend_7d", skewed_value=500.0, event_ts=2000)
    lookup = fs.get_online_features("E-CLOCK", ["spend_7d"], now_ts=1500)
    assert lookup["spend_7d"].age_seconds == -500
    assert lookup["spend_7d"].stale is True


def test_sdc_t08_s13_materialize_up_to_ts_respects_cutoff(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "cutoff")
    fs.register_feature(
        sdc_t08_s13_mod.FeatureDefinition(name="spend_7d", ttl_seconds=1000, default_value=0.0)
    )
    fs.ingest_offline_events(
        pd.DataFrame(
            [
                {"entity_id": "U-1", "feature_name": "spend_7d", "feature_value": 100.0, "event_ts": 100},
                {"entity_id": "U-1", "feature_name": "spend_7d", "feature_value": 999.0, "event_ts": 500},
            ]
        )
    )
    fs.materialize_to_online(up_to_ts=300)
    rec = fs.get_online_features("U-1", ["spend_7d"], now_ts=350)["spend_7d"]
    assert rec.value == 100.0
    assert rec.event_ts == 100


def test_sdc_t08_s13_missing_columns_raises_value_error(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "bad_cols")
    with pytest.raises(ValueError, match="Missing required columns"):
        fs.ingest_offline_events(pd.DataFrame([{"entity_id": "U-1"}]))


def test_sdc_t08_s13_parity_catches_missing_online_materialization(
    sdc_t08_s13_mod: Any, tmp_path: Path
) -> None:
    fs = sdc_t08_s13_mod.DualFeatureStore(tmp_path / "missing_online")
    fs.ingest_offline_events(
        pd.DataFrame(
            [{"entity_id": "U-MISS", "feature_name": "spend_7d", "feature_value": 75.0, "event_ts": 100}]
        )
    )
    # Intentionally skip materialize_to_online()
    report = fs.audit_training_serving_parity(["U-MISS"], ["spend_7d"], eval_ts=200)
    assert report.passed is False
    assert report.mismatches[0].reason == "missing_side"


def test_sdc_t08_s13_cli_main_exits_zero(sdc_t08_s13_mod: Any) -> None:
    assert sdc_t08_s13_mod.main() == 0
