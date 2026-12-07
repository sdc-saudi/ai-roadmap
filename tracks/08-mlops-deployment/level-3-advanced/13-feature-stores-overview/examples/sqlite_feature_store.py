#!/usr/bin/env python3
"""Station 13 Example: Dual Offline/Online SQLite Feature Store with As-Of Joins & TTL."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass
class SQLiteFeatureStore:
    """In-memory SQLite Feature Store providing offline point-in-time joins and online TTL lookup."""

    conn: sqlite3.Connection

    @classmethod
    def create_in_memory(cls) -> "SQLiteFeatureStore":
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript(
            """
            CREATE TABLE offline_feature_history (
                entity_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                feature_value REAL NOT NULL,
                event_ts INTEGER NOT NULL
            );
            CREATE TABLE online_feature_values (
                entity_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                feature_value REAL NOT NULL,
                event_ts INTEGER NOT NULL,
                ttl_seconds INTEGER NOT NULL,
                PRIMARY KEY (entity_id, feature_name)
            );
            """
        )
        return cls(conn=conn)

    def ingest_feature_event(
        self,
        entity_id: str,
        feature_name: str,
        value: float,
        event_ts: int,
        ttl_seconds: int = 3600,
    ) -> None:
        """Write immutable feature event to offline store and materialize latest value to online store."""
        self.conn.execute(
            "INSERT INTO offline_feature_history (entity_id, feature_name, feature_value, event_ts) VALUES (?, ?, ?, ?)",
            (entity_id, feature_name, value, event_ts),
        )
        row = self.conn.execute(
            "SELECT event_ts FROM online_feature_values WHERE entity_id = ? AND feature_name = ?",
            (entity_id, feature_name),
        ).fetchone()
        if row is None or event_ts >= int(row["event_ts"]):
            self.conn.execute(
                """
                INSERT INTO online_feature_values (entity_id, feature_name, feature_value, event_ts, ttl_seconds)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entity_id, feature_name) DO UPDATE SET
                    feature_value = excluded.feature_value,
                    event_ts = excluded.event_ts,
                    ttl_seconds = excluded.ttl_seconds
                """,
                (entity_id, feature_name, value, event_ts, ttl_seconds),
            )
        self.conn.commit()

    def point_in_time_join(
        self,
        entity_labels: list[tuple[str, int, int]],
        feature_names: list[str],
    ) -> list[dict[str, object]]:
        """Perform leakage-safe as-of join (event_ts <= label_ts) for each training example."""
        dataset: list[dict[str, object]] = []
        for entity_id, label_ts, target in entity_labels:
            record: dict[str, object] = {
                "entity_id": entity_id,
                "label_ts": label_ts,
                "target": target,
            }
            for fname in feature_names:
                row = self.conn.execute(
                    """
                    SELECT feature_value, event_ts
                    FROM offline_feature_history
                    WHERE entity_id = ? AND feature_name = ? AND event_ts <= ?
                    ORDER BY event_ts DESC
                    LIMIT 1
                    """,
                    (entity_id, fname, label_ts),
                ).fetchone()
                record[fname] = float(row["feature_value"]) if row else None
                record[f"{fname}_ts"] = int(row["event_ts"]) if row else None
            dataset.append(record)
        return dataset

    def get_online_features(
        self,
        entity_id: str,
        feature_names: list[str],
        now_ts: int,
    ) -> dict[str, dict[str, object]]:
        """Fetch latest online features while checking TTL freshness against now_ts."""
        out: dict[str, dict[str, object]] = {}
        for fname in feature_names:
            row = self.conn.execute(
                """
                SELECT feature_value, event_ts, ttl_seconds
                FROM online_feature_values
                WHERE entity_id = ? AND feature_name = ?
                """,
                (entity_id, fname),
            ).fetchone()
            if row is None:
                out[fname] = {"value": None, "stale": True, "age_seconds": None}
                continue
            age = now_ts - int(row["event_ts"])
            stale = age > int(row["ttl_seconds"])
            out[fname] = {
                "value": float(row["feature_value"]),
                "stale": stale,
                "age_seconds": age,
            }
        return out


def main() -> int:
    fs = SQLiteFeatureStore.create_in_memory()
    # Ingest timeline for user U-101: spend at t=100, updated at t=500 (future relative to label at t=300!)
    fs.ingest_feature_event("U-101", "spend_7d", 150.0, event_ts=100, ttl_seconds=600)
    fs.ingest_feature_event("U-101", "tx_count_24h", 3.0, event_ts=200, ttl_seconds=300)
    fs.ingest_feature_event("U-101", "spend_7d", 980.0, event_ts=500, ttl_seconds=600)

    # Label recorded at t=300 MUST see spend_7d=150.0 (NOT 980.0 from t=500!)
    pit_rows = fs.point_in_time_join([("U-101", 300, 1)], ["spend_7d", "tx_count_24h"])
    print("Point-in-Time Training Row (label_ts=300):", pit_rows[0])

    online_fresh = fs.get_online_features("U-101", ["spend_7d", "tx_count_24h"], now_ts=550)
    print("Online Lookup at t=550:", online_fresh)

    online_stale = fs.get_online_features("U-101", ["spend_7d", "tx_count_24h"], now_ts=1200)
    print("Online Lookup at t=1200 (Stale check):", online_stale)

    assert pit_rows[0]["spend_7d"] == 150.0
    assert pit_rows[0]["tx_count_24h"] == 3.0
    assert online_fresh["spend_7d"]["value"] == 980.0 and online_fresh["spend_7d"]["stale"] is False
    assert online_fresh["tx_count_24h"]["stale"] is True  # age=350 > ttl=300
    assert online_stale["spend_7d"]["stale"] is True
    print("Station 13 feature store checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
