#!/usr/bin/env python3
"""Module 09 Example: Relational SQLite analytics with enforced Foreign Keys, CTEs, Window Functions, and safe params."""

from __future__ import annotations

import sqlite3
from typing import Any

SCHEMA_SQL = """
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE courses (
    course_id INTEGER PRIMARY KEY,
    track TEXT NOT NULL,
    title TEXT NOT NULL
);

CREATE TABLE enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    course_id INTEGER NOT NULL,
    completed INTEGER NOT NULL CHECK (completed IN (0, 1)),
    score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE RESTRICT,
    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE RESTRICT
);

CREATE INDEX idx_users_city ON users(city);
CREATE INDEX idx_enrollments_user ON enrollments(user_id);
CREATE INDEX idx_enrollments_course ON enrollments(course_id);
"""

SEED_USERS: list[tuple[int, str, str]] = [
    (1, "Faisal", "Riyadh"),
    (2, "Sara", "Jeddah"),
    (3, "Omar", "Riyadh"),
    (4, "Lama", "Dammam"),  # Inactive learner (zero enrollments)
    (5, "Noura", "Khobar"),
]

SEED_COURSES: list[tuple[int, str, str]] = [
    (10, "AI Engineering", "Prompt Design & JSON"),
    (11, "AI Engineering", "RAG Pipelines"),
    (12, "AI Engineering", "Tracing & Evals"),
    (20, "Machine Learning", "Splits & Leakage"),
    (21, "Machine Learning", "Tree Ensembles"),
    (22, "Machine Learning", "Feature Engineering"),  # No completed enrollments yet
]

SEED_ENROLLMENTS: list[tuple[int, int, int, int, int]] = [
    (1, 1, 10, 1, 95),
    (2, 1, 11, 1, 91),
    (3, 2, 10, 1, 88),
    (4, 2, 20, 0, 60),
    (5, 3, 12, 1, 94),
    (6, 3, 21, 1, 89),
    (7, 1, 20, 1, 85),
    (8, 5, 11, 1, 93),
    (9, 5, 22, 0, 72),
]


def connect_sqlite(db_path: str = ":memory:") -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and enforced PRAGMA foreign_keys = ON."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    fk_state = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    if fk_state != 1:
        conn.close()
        raise RuntimeError("Failed to enable SQLite foreign key enforcement.")
    return conn


def create_demo_db(db_path: str = ":memory:") -> sqlite3.Connection:
    """Create the canonical users/courses/enrollments schema with FK enforcement and seed data."""
    conn = connect_sqlite(db_path)
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)
    cur.executemany("INSERT INTO users (user_id, name, city) VALUES (?, ?, ?)", SEED_USERS)
    cur.executemany("INSERT INTO courses (course_id, track, title) VALUES (?, ?, ?)", SEED_COURSES)
    cur.executemany(
        "INSERT INTO enrollments (enrollment_id, user_id, course_id, completed, score) VALUES (?, ?, ?, ?, ?)",
        SEED_ENROLLMENTS,
    )
    conn.commit()
    return conn


def insert_enrollment(
    conn: sqlite3.Connection,
    enrollment_id: int,
    user_id: int,
    course_id: int,
    completed: int,
    score: int,
) -> None:
    """Insert a single enrollment safely with parameterized placeholders (raises IntegrityError on FK/CHECK violation)."""
    conn.execute(
        "INSERT INTO enrollments (enrollment_id, user_id, course_id, completed, score) VALUES (?, ?, ?, ?, ?)",
        (enrollment_id, user_id, course_id, completed, score),
    )
    conn.commit()


def get_inactive_users(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return learners with zero enrollment rows using a LEFT JOIN anti-join."""
    rows = conn.execute(
        """
        SELECT u.user_id, u.name, u.city
        FROM users u
        LEFT JOIN enrollments e ON u.user_id = e.user_id
        WHERE e.enrollment_id IS NULL
        ORDER BY u.user_id
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_courses_without_completions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return courses that have zero completed enrollments (completed = 1) using LEFT JOIN predicate placement."""
    rows = conn.execute(
        """
        SELECT c.course_id, c.track, c.title
        FROM courses c
        LEFT JOIN enrollments e
            ON c.course_id = e.course_id
           AND e.completed = 1
        WHERE e.enrollment_id IS NULL
        ORDER BY c.course_id
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_top_courses_per_track(conn: sqlite3.Connection, top_n: int = 2) -> list[dict[str, Any]]:
    """Rank courses per track by average score using CTEs and ROW_NUMBER() window function."""
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    rows = conn.execute(
        """
        WITH course_stats AS (
            SELECT
                c.course_id,
                c.track,
                c.title,
                ROUND(AVG(e.score), 2) AS avg_score,
                COUNT(e.enrollment_id) AS learners
            FROM courses c
            INNER JOIN enrollments e ON c.course_id = e.course_id
            GROUP BY c.course_id, c.track, c.title
        ),
        ranked AS (
            SELECT
                track,
                title,
                avg_score,
                learners,
                ROW_NUMBER() OVER (
                    PARTITION BY track
                    ORDER BY avg_score DESC, learners DESC, course_id ASC
                ) AS rn
            FROM course_stats
        )
        SELECT track, title, avg_score, learners, rn
        FROM ranked
        WHERE rn <= ?
        ORDER BY track, rn
        """,
        (top_n,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_user_completion_rates(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Compute completion percentage per learner avoiding integer truncation and division by zero."""
    rows = conn.execute(
        """
        SELECT
            u.user_id,
            u.name,
            COUNT(e.enrollment_id) AS total_enrollments,
            COALESCE(SUM(e.completed), 0) AS completed_count,
            ROUND(
                COALESCE(SUM(e.completed) * 100.0 / NULLIF(COUNT(e.enrollment_id), 0), 0.0),
                1
            ) AS completion_rate_pct
        FROM users u
        LEFT JOIN enrollments e ON u.user_id = e.user_id
        GROUP BY u.user_id, u.name
        ORDER BY u.user_id
        """
    ).fetchall()
    return [dict(r) for r in rows]


def get_learners_by_city(conn: sqlite3.Connection, city: str) -> list[dict[str, Any]]:
    """Safely filter learners by city using parameterized SQL (?) to prevent SQL injection."""
    rows = conn.execute(
        """
        SELECT u.user_id, u.name, COUNT(e.enrollment_id) AS enrollments
        FROM users u
        LEFT JOIN enrollments e ON u.user_id = e.user_id
        WHERE u.city = ?
        GROUP BY u.user_id, u.name
        ORDER BY enrollments DESC, u.name ASC
        """,
        (city,),
    ).fetchall()
    return [dict(r) for r in rows]


def explain_city_query_plan(conn: sqlite3.Connection, city: str = "Riyadh") -> list[str]:
    """Inspect SQLite EXPLAIN QUERY PLAN for indexed city lookup."""
    rows = conn.execute(
        """
        EXPLAIN QUERY PLAN
        SELECT u.user_id, u.name
        FROM users u
        WHERE u.city = ?
        """,
        (city,),
    ).fetchall()
    return [str(r["detail"]) for r in rows]


def main() -> int:
    """Run all relational SQLite demos, FK enforcement check, and safety assertions."""
    conn = create_demo_db()
    try:
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1

        # Prove FK enforcement rejects orphan user_id
        try:
            insert_enrollment(conn, 999, 9999, 10, 1, 90)
            raise AssertionError("Expected IntegrityError for orphan user_id!")
        except sqlite3.IntegrityError as exc:
            print(f"Foreign key guard verified (orphan rejected): {exc}")

        inactive = get_inactive_users(conn)
        uncompleted_courses = get_courses_without_completions(conn)
        top_courses = get_top_courses_per_track(conn, top_n=2)
        completion_rates = get_user_completion_rates(conn)
        riyadh_learners = get_learners_by_city(conn, "Riyadh")
        injection_result = get_learners_by_city(conn, "Riyadh' OR '1'='1")
        query_plan = explain_city_query_plan(conn, "Riyadh")

        print("\nInactive learners:", inactive)
        print("Courses with zero completions:", uncompleted_courses)
        print("\nTop-2 courses per track:")
        for row in top_courses:
            print(f"  - [{row['track']} #{row['rn']}] {row['title']} (avg={row['avg_score']}, n={row['learners']})")
        print("\nCompletion rates:", completion_rates)
        print("\nLearners in Riyadh:", riyadh_learners)
        print("SQL injection attempt result:", injection_result)
        print("EXPLAIN QUERY PLAN:", query_plan)

        assert len(inactive) == 1 and inactive[0]["name"] == "Lama"
        assert len(uncompleted_courses) == 1 and uncompleted_courses[0]["course_id"] == 22
        assert len(top_courses) == 4
        assert sum(r["enrollments"] for r in riyadh_learners) == 5
        assert injection_result == []
        assert any("idx_users_city" in step for step in query_plan)
    finally:
        conn.close()

    print("\nAll SQLite relational, FK, window-function, and safety assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
