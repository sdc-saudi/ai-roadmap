"""Proof-of-Build Checkpoint tests for Station Zero / Module 09 (SQL & Databases)."""

from __future__ import annotations

import sqlite3
from typing import Any

import pytest


def test_foreign_keys_pragma_enabled_and_orphan_insert_raises_integrity_error(
    sql_mod: Any, demo_conn: sqlite3.Connection
) -> None:
    fk_flag = demo_conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert fk_flag == 1

    # Orphan user_id must be rejected with sqlite3.IntegrityError
    with pytest.raises(sqlite3.IntegrityError):
        sql_mod.insert_enrollment(demo_conn, 901, 9999, 10, 1, 90)

    # Orphan course_id must be rejected with sqlite3.IntegrityError
    with pytest.raises(sqlite3.IntegrityError):
        sql_mod.insert_enrollment(demo_conn, 902, 1, 8888, 1, 90)

    # CHECK constraints must also block out-of-range score or invalid completed flag
    with pytest.raises(sqlite3.IntegrityError):
        sql_mod.insert_enrollment(demo_conn, 903, 1, 10, 2, 85)
    with pytest.raises(sqlite3.IntegrityError):
        sql_mod.insert_enrollment(demo_conn, 904, 1, 10, 1, 150)

    # Deleting a referenced parent user must fail under ON DELETE RESTRICT
    with pytest.raises(sqlite3.IntegrityError):
        demo_conn.execute("DELETE FROM users WHERE user_id = 1;")


def test_left_join_anti_joins_preserve_zero_match_entities(
    sql_mod: Any, demo_conn: sqlite3.Connection
) -> None:
    inactive = sql_mod.get_inactive_users(demo_conn)
    assert len(inactive) == 1
    assert inactive[0]["name"] == "Lama"
    assert inactive[0]["city"] == "Dammam"

    no_completions = sql_mod.get_courses_without_completions(demo_conn)
    assert len(no_completions) == 1
    assert no_completions[0]["course_id"] == 22
    assert no_completions[0]["title"] == "Feature Engineering"


def test_cte_window_function_top_courses_per_track(
    sql_mod: Any, demo_conn: sqlite3.Connection
) -> None:
    top2 = sql_mod.get_top_courses_per_track(demo_conn, top_n=2)
    assert len(top2) == 4

    ai_top = [r for r in top2 if r["track"] == "AI Engineering"]
    ml_top = [r for r in top2 if r["track"] == "Machine Learning"]

    assert [r["title"] for r in ai_top] == ["Tracing & Evals", "RAG Pipelines"]
    assert ai_top[0]["avg_score"] == pytest.approx(94.0)
    assert ai_top[1]["avg_score"] == pytest.approx(92.0)

    assert [r["title"] for r in ml_top] == ["Tree Ensembles", "Splits & Leakage"]
    assert ml_top[0]["avg_score"] == pytest.approx(89.0)
    assert ml_top[1]["avg_score"] == pytest.approx(72.5)


def test_completion_rates_avoid_integer_division_and_handle_inactive_users(
    sql_mod: Any, demo_conn: sqlite3.Connection
) -> None:
    rates = {r["name"]: r for r in sql_mod.get_user_completion_rates(demo_conn)}

    assert rates["Faisal"]["completion_rate_pct"] == pytest.approx(100.0)
    assert rates["Sara"]["completion_rate_pct"] == pytest.approx(50.0)  # 1/2 -> 50.0, not 0!
    assert rates["Omar"]["completion_rate_pct"] == pytest.approx(100.0)
    assert rates["Lama"]["completion_rate_pct"] == pytest.approx(0.0)  # zero enrollments -> 0.0 via NULLIF/COALESCE
    assert rates["Noura"]["completion_rate_pct"] == pytest.approx(50.0)


def test_parameterized_query_blocks_sql_injection_and_uses_index(
    sql_mod: Any, demo_conn: sqlite3.Connection
) -> None:
    riyadh = sql_mod.get_learners_by_city(demo_conn, "Riyadh")
    assert [r["name"] for r in riyadh] == ["Faisal", "Omar"]
    assert sum(r["enrollments"] for r in riyadh) == 5

    # Classic tautology & stacked DROP injection attempts must return empty and leave schema intact
    assert sql_mod.get_learners_by_city(demo_conn, "Riyadh' OR '1'='1") == []
    assert sql_mod.get_learners_by_city(demo_conn, "Riyadh'; DROP TABLE users; --") == []
    total_users = demo_conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
    assert total_users == 5

    plan = sql_mod.explain_city_query_plan(demo_conn, "Riyadh")
    assert any("idx_users_city" in step for step in plan)


def test_cli_main_runs_cleanly(sql_mod: Any) -> None:
    assert sql_mod.main() == 0
