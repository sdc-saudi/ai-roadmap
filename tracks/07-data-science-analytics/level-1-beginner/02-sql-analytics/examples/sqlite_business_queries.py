#!/usr/bin/env python3
"""Station 02 Example: SQL Analytics in SQLite (JOIN fan-out prevention, LEFT JOIN, GROUP BY, HAVING, CASE)."""

from __future__ import annotations

import sqlite3


def build_analytics_db() -> sqlite3.Connection:
    """Create and seed an in-memory SQLite commerce database."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            city TEXT NOT NULL,
            segment TEXT NOT NULL
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price_sar REAL NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(order_id),
            product_id INTEGER NOT NULL REFERENCES products(product_id),
            qty INTEGER NOT NULL,
            discount_sar REAL NOT NULL
        );
        """
    )

    customers = [
        (1, "سارة العتيبي", "Riyadh", "Enterprise"),
        (2, "خالد الدوسري", "Jeddah", "SMB"),
        (3, "نورة القحطاني", "Riyadh", "Enterprise"),
        (4, "فهد الحربي", "Dammam", "SMB"),
        (5, "ريم الغامدي", "Jeddah", "Individual"),
        (6, "عمر الشهري", "Khobar", "SMB"),
    ]
    products = [
        (10, "Cloud BI Seat", "Software", 450.0),
        (11, "SQL Workshop", "Training", 300.0),
        (12, "ETL Connector", "Software", 700.0),
    ]
    orders = [
        (101, 1, "2025-01-05", "completed"),
        (102, 1, "2025-02-10", "completed"),
        (103, 2, "2025-01-18", "completed"),
        (104, 3, "2025-02-02", "completed"),
        (105, 4, "2025-02-15", "refunded"),
        (106, 5, "2025-02-20", "completed"),
    ]
    order_items = [
        (1, 101, 10, 2, 50.0),   # 900 - 50 = 850
        (2, 101, 11, 1, 0.0),    # 300
        (3, 102, 12, 1, 100.0),  # 600
        (4, 103, 10, 1, 0.0),    # 450
        (5, 104, 12, 2, 150.0),  # 1400 - 150 = 1250
        (6, 105, 11, 1, 0.0),    # refunded order
        (7, 106, 11, 2, 50.0),   # 600 - 50 = 550
    ]

    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", order_items)
    conn.commit()
    return conn


def query_city_revenue_safe(conn: sqlite3.Connection) -> list[dict[str, object]]:
    """Aggregate line items in a CTE before joining to prevent 1-to-Many fan-out."""
    sql = """
    WITH order_totals AS (
        SELECT
            oi.order_id,
            SUM(oi.qty * p.unit_price_sar - oi.discount_sar) AS order_net_sar,
            SUM(oi.qty) AS total_units
        FROM order_items oi
        JOIN products p ON p.product_id = oi.product_id
        GROUP BY oi.order_id
    )
    SELECT
        c.city,
        COUNT(DISTINCT o.order_id) AS completed_orders,
        SUM(ot.total_units) AS units_sold,
        ROUND(SUM(ot.order_net_sar), 2) AS net_revenue_sar,
        CASE
            WHEN SUM(ot.order_net_sar) >= 1500 THEN 'Tier-1'
            WHEN SUM(ot.order_net_sar) >= 500 THEN 'Tier-2'
            ELSE 'Tier-3'
        END AS city_tier
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    JOIN order_totals ot ON ot.order_id = o.order_id
    WHERE o.status = 'completed'
    GROUP BY c.city
    HAVING SUM(ot.order_net_sar) > 0
    ORDER BY net_revenue_sar DESC
    """
    return [dict(row) for row in conn.execute(sql).fetchall()]


def query_inactive_customers(conn: sqlite3.Connection) -> list[dict[str, object]]:
    """Find customers without any completed order using LEFT JOIN."""
    sql = """
    SELECT c.customer_id, c.full_name, c.city, c.segment
    FROM customers c
    LEFT JOIN orders o
        ON o.customer_id = c.customer_id AND o.status = 'completed'
    WHERE o.order_id IS NULL
    ORDER BY c.customer_id
    """
    return [dict(row) for row in conn.execute(sql).fetchall()]


def query_segment_by_param(conn: sqlite3.Connection, segment_name: str) -> list[dict[str, object]]:
    """Parameterized query preventing SQL injection."""
    sql = """
    SELECT c.full_name, c.city, COUNT(o.order_id) AS completed_count
    FROM customers c
    LEFT JOIN orders o
        ON o.customer_id = c.customer_id AND o.status = 'completed'
    WHERE c.segment = ?
    GROUP BY c.customer_id, c.full_name, c.city
    ORDER BY completed_count DESC, c.customer_id
    """
    return [dict(row) for row in conn.execute(sql, (segment_name,)).fetchall()]


def main() -> int:
    conn = build_analytics_db()
    city_rows = query_city_revenue_safe(conn)
    inactive = query_inactive_customers(conn)
    smb = query_segment_by_param(conn, "SMB")

    print("=== City Revenue (Completed Orders, Fan-Out Safe) ===")
    for row in city_rows:
        print(" ", row)
    print("\n=== Customers Without Completed Orders (LEFT JOIN) ===")
    for row in inactive:
        print(" ", row)
    print("\n=== Parameterized Segment Lookup (SMB) ===")
    for row in smb:
        print(" ", row)

    total_rev = sum(float(r["net_revenue_sar"]) for r in city_rows)
    assert total_rev == 4000.0
    assert [r["customer_id"] for r in inactive] == [4, 6]
    assert len(smb) == 3
    print("\nAll SQL analytics checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
