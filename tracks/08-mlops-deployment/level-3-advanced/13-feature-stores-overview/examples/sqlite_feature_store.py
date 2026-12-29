#!/usr/bin/env python3
"""Station 13: Dual Offline (DuckDB ASOF JOIN) + Online (Indexed SQLite) Feature Store Lab.

Demonstrates production point-in-time correctness and training-serving skew detection without
requiring a heavy cloud cluster:
  1. Offline Store (`DuckDB`): Append-only feature event log with genuine `ASOF LEFT JOIN`
     point-in-time training set generation (`event_ts <= label_ts`, 0 future leakage) vs a naive
     latest-value join that quantitatively proves target/future leakage.
  2. Online Serving Store (`SQLite`): Materialized low-latency serving table backed by an explicit
     composite index `idx_online_entity_feature_ts ON online_features(entity_id, feature_name, event_ts DESC)`
     verified via `EXPLAIN QUERY PLAN`, with per-feature TTL staleness & safe fallback defaults.
  3. Training-Serving Skew Parity Verifier: Cross-checks offline DuckDB point-in-time values
     against materialized SQLite online serving values to catch silent transform or unit drift.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class FeatureDefinition(BaseModel):
    """Schema contract for a registered feature across offline and online stores."""

    model_config = ConfigDict(extra="forbid")

    name: str
    ttl_seconds: int = Field(gt=0)
    default_value: float = 0.0
    description: str = ""


class OnlineFeatureLookup(BaseModel):
    """Result of an online feature lookup with TTL freshness and fallback tracking."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    value: float | None
    event_ts: int | None
    age_seconds: int | None
    ttl_seconds: int | None
    stale: bool
    used_fallback: bool


class LeakageAuditReport(BaseModel):
    """Quantitative comparison proving naive latest-join future leakage vs DuckDB ASOF JOIN."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    total_label_rows: int
    naive_leaky_rows: int
    naive_leakage_rate: float
    asof_leaky_rows: int
    asof_leakage_rate: float
    max_future_leak_seconds: int
    mean_abs_value_distortion: float


class ParityMismatch(BaseModel):
    """Single detected offline-vs-online training-serving skew mismatch."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    feature_name: str
    offline_value: float | None
    online_value: float | None
    abs_diff: float | None
    reason: str


class ParityAuditReport(BaseModel):
    """Batch offline-vs-online training-serving parity verification report."""

    model_config = ConfigDict(extra="forbid")

    eval_ts: int
    checked_pairs: int
    passed: bool
    max_abs_diff: float
    staleness_rate: float
    mismatches: list[ParityMismatch] = Field(default_factory=list)


class DualFeatureStore:
    """Dual Offline (DuckDB) + Online (Indexed SQLite) Feature Store."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_path = self.work_dir / "offline_store.duckdb"
        self.sqlite_path = self.work_dir / "online_store.sqlite"
        self.registry: dict[str, FeatureDefinition] = {}

        self._init_offline_duckdb()
        self._init_online_sqlite()

    def _init_offline_duckdb(self) -> None:
        con = duckdb.connect(str(self.duckdb_path))
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS offline_features (
                    entity_id VARCHAR NOT NULL,
                    feature_name VARCHAR NOT NULL,
                    feature_value DOUBLE NOT NULL,
                    event_ts BIGINT NOT NULL
                );
                """
            )
        finally:
            con.close()

    def _init_online_sqlite(self) -> None:
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS online_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_id TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    feature_value REAL NOT NULL,
                    event_ts INTEGER NOT NULL,
                    ttl_seconds INTEGER NOT NULL,
                    UNIQUE (entity_id, feature_name, event_ts)
                );
                CREATE INDEX IF NOT EXISTS idx_online_entity_feature_ts
                    ON online_features(entity_id, feature_name, event_ts DESC);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def register_feature(self, definition: FeatureDefinition) -> None:
        self.registry[definition.name] = definition

    def ingest_offline_events(self, events_df: pd.DataFrame) -> int:
        """Append immutable timestamped feature events to the DuckDB offline store."""
        required = {"entity_id", "feature_name", "feature_value", "event_ts"}
        missing = required - set(events_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for offline ingestion: {sorted(missing)}")

        ordered = events_df[["entity_id", "feature_name", "feature_value", "event_ts"]].copy()
        ordered["entity_id"] = ordered["entity_id"].astype(str)
        ordered["feature_name"] = ordered["feature_name"].astype(str)
        ordered["feature_value"] = ordered["feature_value"].astype(float)
        ordered["event_ts"] = ordered["event_ts"].astype(np.int64)

        con = duckdb.connect(str(self.duckdb_path))
        try:
            con.register("incoming_events", ordered)
            con.execute("INSERT INTO offline_features SELECT * FROM incoming_events")
            return int(len(ordered))
        finally:
            con.close()

    def build_point_in_time_training_set_asof(
        self,
        labels_df: pd.DataFrame,
        feature_names: list[str],
    ) -> pd.DataFrame:
        """Build a leakage-free training dataset using native DuckDB ASOF LEFT JOIN."""
        base = labels_df[["entity_id", "label_ts", "target"]].copy()
        base["entity_id"] = base["entity_id"].astype(str)
        base["label_ts"] = base["label_ts"].astype(np.int64)
        base["target"] = base["target"].astype(int)

        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            result = base.copy()
            con.register("labels_tbl", base)
            for fname in feature_names:
                joined = con.execute(
                    """
                    WITH feat AS (
                        SELECT entity_id, feature_value, event_ts
                        FROM offline_features
                        WHERE feature_name = ?
                        ORDER BY entity_id, event_ts
                    ),
                    lbl AS (
                        SELECT ROW_NUMBER() OVER () AS row_idx, entity_id, label_ts
                        FROM labels_tbl
                    )
                    SELECT
                        lbl.row_idx,
                        feat.feature_value AS val,
                        feat.event_ts AS val_ts
                    FROM lbl
                    ASOF LEFT JOIN feat
                        ON lbl.entity_id = feat.entity_id
                       AND lbl.label_ts >= feat.event_ts
                    ORDER BY lbl.row_idx
                    """,
                    [fname],
                ).df()
                result[fname] = joined["val"].to_numpy()
                result[f"{fname}_ts"] = joined["val_ts"].to_numpy()
            return result
        finally:
            con.close()

    def build_naive_leaky_training_set(
        self,
        labels_df: pd.DataFrame,
        feature_names: list[str],
    ) -> pd.DataFrame:
        """Anti-pattern baseline: joins latest global feature snapshot regardless of label_ts."""
        base = labels_df[["entity_id", "label_ts", "target"]].copy()
        base["entity_id"] = base["entity_id"].astype(str)
        base["label_ts"] = base["label_ts"].astype(np.int64)
        base["target"] = base["target"].astype(int)

        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            result = base.copy()
            con.register("labels_tbl", base)
            for fname in feature_names:
                joined = con.execute(
                    """
                    WITH latest_feat AS (
                        SELECT
                            entity_id,
                            ARG_MAX(feature_value, event_ts) AS val,
                            MAX(event_ts) AS val_ts
                        FROM offline_features
                        WHERE feature_name = ?
                        GROUP BY entity_id
                    ),
                    lbl AS (
                        SELECT ROW_NUMBER() OVER () AS row_idx, entity_id
                        FROM labels_tbl
                    )
                    SELECT lbl.row_idx, lf.val, lf.val_ts
                    FROM lbl
                    LEFT JOIN latest_feat lf ON lbl.entity_id = lf.entity_id
                    ORDER BY lbl.row_idx
                    """,
                    [fname],
                ).df()
                result[fname] = joined["val"].to_numpy()
                result[f"{fname}_ts"] = joined["val_ts"].to_numpy()
            return result
        finally:
            con.close()

    def quantify_future_leakage(
        self,
        labels_df: pd.DataFrame,
        feature_name: str,
    ) -> LeakageAuditReport:
        """Quantitatively prove future leakage in naive joins vs 0 leakage in DuckDB ASOF JOIN."""
        asof_df = self.build_point_in_time_training_set_asof(labels_df, [feature_name])
        naive_df = self.build_naive_leaky_training_set(labels_df, [feature_name])

        ts_col = f"{feature_name}_ts"
        n_rows = int(len(labels_df))

        naive_future_mask = naive_df[ts_col].notna() & (naive_df[ts_col] > naive_df["label_ts"])
        asof_future_mask = asof_df[ts_col].notna() & (asof_df[ts_col] > asof_df["label_ts"])

        naive_leaky_count = int(naive_future_mask.sum())
        asof_leaky_count = int(asof_future_mask.sum())

        if naive_leaky_count > 0:
            deltas = (naive_df.loc[naive_future_mask, ts_col] - naive_df.loc[naive_future_mask, "label_ts"]).to_numpy(
                dtype=np.int64
            )
            max_delta = int(np.max(deltas))
        else:
            max_delta = 0

        both_valid = asof_df[feature_name].notna() & naive_df[feature_name].notna()
        if bool(both_valid.any()):
            distortion = float(
                np.mean(np.abs(naive_df.loc[both_valid, feature_name] - asof_df.loc[both_valid, feature_name]))
            )
        else:
            distortion = 0.0

        return LeakageAuditReport(
            feature_name=feature_name,
            total_label_rows=n_rows,
            naive_leaky_rows=naive_leaky_count,
            naive_leakage_rate=round(naive_leaky_count / max(1, n_rows), 4),
            asof_leaky_rows=asof_leaky_count,
            asof_leakage_rate=round(asof_leaky_count / max(1, n_rows), 4),
            max_future_leak_seconds=max_delta,
            mean_abs_value_distortion=round(distortion, 4),
        )

    def materialize_to_online(self, *, up_to_ts: int | None = None) -> int:
        """Materialize latest offline feature values (optionally <= up_to_ts) into indexed SQLite."""
        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            if up_to_ts is None:
                latest_df = con.execute(
                    """
                    SELECT
                        entity_id,
                        feature_name,
                        ARG_MAX(feature_value, event_ts) AS feature_value,
                        MAX(event_ts) AS event_ts
                    FROM offline_features
                    GROUP BY entity_id, feature_name
                    """
                ).df()
            else:
                latest_df = con.execute(
                    """
                    SELECT
                        entity_id,
                        feature_name,
                        ARG_MAX(feature_value, event_ts) AS feature_value,
                        MAX(event_ts) AS event_ts
                    FROM offline_features
                    WHERE event_ts <= ?
                    GROUP BY entity_id, feature_name
                    """,
                    [int(up_to_ts)],
                ).df()
        finally:
            con.close()

        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            written = 0
            for row in latest_df.itertuples(index=False):
                fname = str(row.feature_name)
                ttl = self.registry[fname].ttl_seconds if fname in self.registry else 3600
                conn.execute(
                    """
                    INSERT INTO online_features (entity_id, feature_name, feature_value, event_ts, ttl_seconds)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(entity_id, feature_name, event_ts) DO UPDATE SET
                        feature_value = excluded.feature_value,
                        ttl_seconds = excluded.ttl_seconds
                    """,
                    (str(row.entity_id), fname, float(row.feature_value), int(row.event_ts), int(ttl)),
                )
                written += 1
            conn.commit()
            return written
        finally:
            conn.close()

    def inject_online_serving_skew(
        self, entity_id: str, feature_name: str, skewed_value: float, event_ts: int
    ) -> None:
        """Simulate a real-world online transform bug (e.g., unit mismatch) for skew parity testing."""
        ttl = self.registry[feature_name].ttl_seconds if feature_name in self.registry else 3600
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.execute(
                """
                INSERT INTO online_features (entity_id, feature_name, feature_value, event_ts, ttl_seconds)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entity_id, feature_name, event_ts) DO UPDATE SET
                    feature_value = excluded.feature_value,
                    ttl_seconds = excluded.ttl_seconds
                """,
                (entity_id, feature_name, float(skewed_value), int(event_ts), int(ttl)),
            )
            conn.commit()
        finally:
            conn.close()

    def explain_online_query_plan(self, entity_id: str, feature_name: str) -> list[str]:
        """Return SQLite EXPLAIN QUERY PLAN lines proving composite index utilization."""
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            rows = conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT feature_value, event_ts, ttl_seconds
                FROM online_features
                WHERE entity_id = ? AND feature_name = ?
                ORDER BY event_ts DESC
                LIMIT 1
                """,
                (entity_id, feature_name),
            ).fetchall()
            return [str(r[-1]) for r in rows]
        finally:
            conn.close()

    def get_online_features(
        self,
        entity_id: str,
        feature_names: list[str],
        *,
        now_ts: int,
        use_fallback_defaults: bool = False,
    ) -> dict[str, OnlineFeatureLookup]:
        """Fetch online serving features with TTL staleness guards and optional safe fallbacks."""
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        out: dict[str, OnlineFeatureLookup] = {}
        try:
            for fname in feature_names:
                row = conn.execute(
                    """
                    SELECT feature_value, event_ts, ttl_seconds
                    FROM online_features
                    WHERE entity_id = ? AND feature_name = ?
                    ORDER BY event_ts DESC
                    LIMIT 1
                    """,
                    (entity_id, fname),
                ).fetchone()
                default_val = self.registry[fname].default_value if fname in self.registry else None
                if row is None:
                    out[fname] = OnlineFeatureLookup(
                        feature_name=fname,
                        value=default_val if use_fallback_defaults else None,
                        event_ts=None,
                        age_seconds=None,
                        ttl_seconds=self.registry[fname].ttl_seconds if fname in self.registry else None,
                        stale=True,
                        used_fallback=bool(use_fallback_defaults and default_val is not None),
                    )
                    continue

                ev_ts = int(row["event_ts"])
                ttl = int(row["ttl_seconds"])
                age = int(now_ts) - ev_ts
                is_stale = age > ttl or age < 0
                raw_val = float(row["feature_value"])

                if is_stale and use_fallback_defaults and default_val is not None:
                    out[fname] = OnlineFeatureLookup(
                        feature_name=fname,
                        value=default_val,
                        event_ts=ev_ts,
                        age_seconds=age,
                        ttl_seconds=ttl,
                        stale=True,
                        used_fallback=True,
                    )
                else:
                    out[fname] = OnlineFeatureLookup(
                        feature_name=fname,
                        value=raw_val,
                        event_ts=ev_ts,
                        age_seconds=age,
                        ttl_seconds=ttl,
                        stale=is_stale,
                        used_fallback=False,
                    )
            return out
        finally:
            conn.close()

    def audit_training_serving_parity(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        *,
        eval_ts: int,
        atol: float = 1e-6,
    ) -> ParityAuditReport:
        """Compare offline DuckDB ASOF values at eval_ts against live SQLite online serving values."""
        eval_labels = pd.DataFrame(
            {
                "entity_id": entity_ids,
                "label_ts": [int(eval_ts)] * len(entity_ids),
                "target": [0] * len(entity_ids),
            }
        )
        offline_df = self.build_point_in_time_training_set_asof(eval_labels, feature_names)

        mismatches: list[ParityMismatch] = []
        max_diff = 0.0
        stale_count = 0
        checked = 0

        for idx, eid in enumerate(entity_ids):
            online = self.get_online_features(eid, feature_names, now_ts=eval_ts, use_fallback_defaults=False)
            for fname in feature_names:
                checked += 1
                off_raw = offline_df.loc[idx, fname]
                off_val = None if pd.isna(off_raw) else float(off_raw)
                on_rec = online[fname]
                if on_rec.stale:
                    stale_count += 1

                if off_val is None and on_rec.value is None:
                    continue
                if off_val is None or on_rec.value is None:
                    mismatches.append(
                        ParityMismatch(
                            entity_id=eid,
                            feature_name=fname,
                            offline_value=off_val,
                            online_value=on_rec.value,
                            abs_diff=None,
                            reason="missing_side",
                        )
                    )
                    continue

                diff = abs(off_val - on_rec.value)
                max_diff = max(max_diff, diff)
                if diff > atol:
                    mismatches.append(
                        ParityMismatch(
                            entity_id=eid,
                            feature_name=fname,
                            offline_value=round(off_val, 6),
                            online_value=round(on_rec.value, 6),
                            abs_diff=round(diff, 6),
                            reason="value_transform_skew",
                        )
                    )

        return ParityAuditReport(
            eval_ts=int(eval_ts),
            checked_pairs=checked,
            passed=len(mismatches) == 0,
            max_abs_diff=round(max_diff, 6),
            staleness_rate=round(stale_count / max(1, checked), 4),
            mismatches=mismatches,
        )


def run_feature_store_lab(work_dir: Path) -> dict[str, Any]:
    """Run the complete Dual DuckDB + Indexed SQLite Feature Store lab inside work_dir."""
    fs = DualFeatureStore(work_dir)
    fs.register_feature(FeatureDefinition(name="spend_7d", ttl_seconds=600, default_value=100.0))
    fs.register_feature(FeatureDefinition(name="tx_count_24h", ttl_seconds=300, default_value=1.0))

    # Multi-entity timeline with deliberate future updates AFTER label_ts (t=300) to expose naive leakage!
    events = pd.DataFrame(
        [
            {"entity_id": "U-101", "feature_name": "spend_7d", "feature_value": 150.0, "event_ts": 100},
            {"entity_id": "U-101", "feature_name": "tx_count_24h", "feature_value": 3.0, "event_ts": 200},
            {"entity_id": "U-101", "feature_name": "spend_7d", "feature_value": 980.0, "event_ts": 500},
            {"entity_id": "U-102", "feature_name": "spend_7d", "feature_value": 85.0, "event_ts": 120},
            {"entity_id": "U-102", "feature_name": "tx_count_24h", "feature_value": 1.0, "event_ts": 150},
            {"entity_id": "U-102", "feature_name": "spend_7d", "feature_value": 640.0, "event_ts": 520},
            {"entity_id": "U-103", "feature_name": "spend_7d", "feature_value": 210.0, "event_ts": 180},
            {"entity_id": "U-103", "feature_name": "tx_count_24h", "feature_value": 4.0, "event_ts": 220},
        ]
    )
    ingested_count = fs.ingest_offline_events(events)

    labels_df = pd.DataFrame(
        [
            {"entity_id": "U-101", "label_ts": 300, "target": 1},
            {"entity_id": "U-102", "label_ts": 300, "target": 0},
            {"entity_id": "U-103", "label_ts": 300, "target": 1},
        ]
    )
    asof_train = fs.build_point_in_time_training_set_asof(labels_df, ["spend_7d", "tx_count_24h"])
    leakage_audit = fs.quantify_future_leakage(labels_df, "spend_7d")

    materialized_count = fs.materialize_to_online(up_to_ts=550)
    query_plan = fs.explain_online_query_plan("U-101", "spend_7d")
    online_fresh = fs.get_online_features("U-101", ["spend_7d", "tx_count_24h"], now_ts=550)
    online_stale_fallback = fs.get_online_features(
        "U-101", ["spend_7d", "tx_count_24h"], now_ts=1300, use_fallback_defaults=True
    )

    parity_clean = fs.audit_training_serving_parity(
        ["U-101", "U-102", "U-103"], ["spend_7d", "tx_count_24h"], eval_ts=550
    )

    # Inject a realistic online transform bug (e.g., USD vs SAR unit conversion skew on U-101 spend_7d)
    fs.inject_online_serving_skew("U-101", "spend_7d", skewed_value=980.0 * 3.75, event_ts=500)
    parity_skewed = fs.audit_training_serving_parity(
        ["U-101", "U-102", "U-103"], ["spend_7d", "tx_count_24h"], eval_ts=550
    )

    return {
        "store": fs,
        "ingested_count": ingested_count,
        "materialized_count": materialized_count,
        "asof_train": asof_train,
        "leakage_audit": leakage_audit,
        "query_plan": query_plan,
        "online_fresh": online_fresh,
        "online_stale_fallback": online_stale_fallback,
        "parity_clean": parity_clean,
        "parity_skewed": parity_skewed,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s13_") as tmp:
        res = run_feature_store_lab(Path(tmp))
        print("Leakage Audit (spend_7d):", res["leakage_audit"].model_dump())
        print("SQLite Online Query Plan:", res["query_plan"])
        print("Parity Clean:", res["parity_clean"].model_dump())
        print("Parity Skewed:", res["parity_skewed"].model_dump())

        assert res["leakage_audit"].naive_leaky_rows == 2
        assert res["leakage_audit"].asof_leaky_rows == 0
        assert res["asof_train"].loc[0, "spend_7d"] == 150.0
        assert res["online_fresh"]["spend_7d"].value == 980.0
        assert res["online_fresh"]["spend_7d"].stale is False
        assert res["online_fresh"]["tx_count_24h"].stale is True  # age=350 > ttl=300
        assert res["online_stale_fallback"]["spend_7d"].used_fallback is True
        assert res["online_stale_fallback"]["spend_7d"].value == 100.0
        assert res["parity_clean"].passed is True
        assert res["parity_skewed"].passed is False
        assert any("idx_online_entity_feature_ts" in step for step in res["query_plan"])

    print("Station 13 dual DuckDB/SQLite feature store checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
