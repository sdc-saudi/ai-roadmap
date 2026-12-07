#!/usr/bin/env python3
"""Module 09 Example: Relational SQLite analytics with JOINs, CTEs, Window Functions, and safe params."""

from __future__ import annotations

import sqlite3


def create_demo_db() -> sqlite3.Connection:
    """Create and seed an in-memory relational database for SDC courses."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.executescript(
        """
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
            score INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id),
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );
        """
    )

    cur.executemany(
        "INSERT INTO users (user_id, name, city) VALUES (?, ?, ?)",
        [
            (1, "Faisal", "Riyadh"),
            (2, "Sara", "Jeddah"),
            (3, "Omar", "Riyadh"),
            (4, "Lama", "Dammam"),  # Inactive learner (no enrollments)
        ],
    )
    cur.executemany(
        "INSERT INTO courses (course_id, track, title) VALUES (?, ?, ?)",
        [
            (10, "AI Engineering", "Prompt Design & JSON"),
            (11, "AI Engineering", "RAG Pipelines"),
            (12, "AI Engineering", "Tracing & Evals"),
            (20, "Machine Learning", "Splits & Leakage"),
            (21, "Machine Learning", "Tree Ensembles"),
        ],
    )
    cur.executemany(
        "INSERT INTO enrollments (enrollment_id, user_id, course_id, completed, score) VALUES (?, ?, ?, ?, ?)",
        [
            (1, 1, 10, 1, 95),
            (2, 1, 11, 1, 91),
            (3, 2, 10, 1, 88),
            (4, 2, 20, 0, 60),
            (5, 3, 12, 1, 94),
            (6, 3, 21, 1, 89),
            (7, 1, 20, 1, 85),
        ],
    )
    conn.commit()
    return conn


def main() -> int:
    conn = create_demo_db()
    cur = conn.cursor()

    # 1. LEFT JOIN to detect learners with zero enrollments
    inactive = cur.execute(
        """
        SELECT u.user_id, u.name, u.city
        FROM users u
        LEFT JOIN enrollments e ON u.user_id = e.user_id
        WHERE e.enrollment_id IS NULL
        """
    ).fetchall()
    print("Inactive learners:", [dict(r) for r in inactive])
    assert len(inactive) == 1 and inactive[0]["name"] == "Lama"

    # 2. CTE + Window Function: Top course by average score per track
    top_per_track = cur.execute(
        """
        WITH course_stats AS (
            SELECT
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
                ROW_NUMBER() OVER (PARTITION BY track ORDER BY avg_score DESC, learners DESC) AS rn
            FROM course_stats
        )
        SELECT track, title, avg_score, learners
        FROM ranked
        WHERE rn = 1
        ORDER BY track
        """
    ).fetchall()
    print("\nTop course per track:")
    for row in top_per_track:
        print(f"  - {row['track']}: {row['title']} (avg={row['avg_score']}, n={row['learners']})")
    assert len(top_per_track) == 2

    # 3. Safe parameterized query (prevents SQL injection)
    target_city = "Riyadh"
    city_rows = cur.execute(
        """
        SELECT u.name, COUNT(e.enrollment_id) AS enrollments
        FROM users u
        LEFT JOIN enrollments e ON u.user_id = e.user_id
        WHERE u.city = ?
        GROUP BY u.user_id, u.name
        ORDER BY enrollments DESC
        """,
        (target_city,),
    ).fetchall()
    print(f"\nLearners in {target_city}:", [dict(r) for r in city_rows])
    assert sum(r["enrollments"] for r in city_rows) == 5

    conn.close()
    print("\nAll SQLite analytical & safety assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
