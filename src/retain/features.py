"""Customer features as of a cutoff date, computed in DuckDB.

Training, batch scoring and the API all call `build_features`, so the numbers a
model sees in production are made the same way as the ones it learned from.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import duckdb
import pandas as pd

ORDER_COLUMNS = {
    "customer_id": "VARCHAR",
    "order_id": "VARCHAR",
    "product_id": "VARCHAR",
    "ordered_at": "TIMESTAMP",
    "quantity": "DOUBLE",
    "unit_price": "DOUBLE",
}

FEATURES = [
    "days_since_last",
    "days_since_first",
    "orders_30d",
    "orders_90d",
    "orders_total",
    "spend_30d",
    "spend_90d",
    "spend_total",
    "average_order",
    "typical_gap",
    "gap_ratio",
    "products_total",
    "return_rate",
]

# Negative quantities are returns. They count towards the return rate, not as orders.
_SQL = """
WITH past AS (
    SELECT * FROM {table}
    WHERE ordered_at < $cutoff AND customer_id IS NOT NULL AND quantity <> 0 AND unit_price >= 0
),
orders AS (
    SELECT customer_id, order_id, min(ordered_at) AS ordered_at, sum(quantity * unit_price) AS spend
    FROM past WHERE quantity > 0 AND unit_price > 0
    GROUP BY customer_id, order_id
),
summary AS (
    SELECT
        customer_id,
        date_diff('second', max(ordered_at), $cutoff) / 86400.0 AS days_since_last,
        date_diff('second', min(ordered_at), $cutoff) / 86400.0 AS days_since_first,
        count(*) FILTER (ordered_at >= $cutoff - INTERVAL 30 DAY) AS orders_30d,
        count(*) FILTER (ordered_at >= $cutoff - INTERVAL 90 DAY) AS orders_90d,
        count(*) AS orders_total,
        coalesce(sum(spend) FILTER (ordered_at >= $cutoff - INTERVAL 30 DAY), 0) AS spend_30d,
        coalesce(sum(spend) FILTER (ordered_at >= $cutoff - INTERVAL 90 DAY), 0) AS spend_90d,
        sum(spend) AS spend_total,
        avg(spend) AS average_order
    FROM orders GROUP BY customer_id
),
lines AS (
    SELECT
        customer_id,
        count(DISTINCT product_id) FILTER (quantity > 0) AS products_total,
        count(*) FILTER (quantity < 0) / count(*) AS return_rate,
        greatest(sum(quantity * unit_price), 0) AS net_spend
    FROM past GROUP BY customer_id
)
SELECT
    customer_id,
    days_since_last, days_since_first, orders_30d, orders_90d, orders_total,
    spend_30d, spend_90d, spend_total, average_order,
    (days_since_first - days_since_last) / nullif(orders_total - 1, 0) AS typical_gap,
    days_since_last / greatest(typical_gap, 1) AS gap_ratio,
    products_total, return_rate, net_spend
FROM summary JOIN lines USING (customer_id)
WHERE days_since_last <= $active_days
ORDER BY customer_id
"""


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def load_orders(con: duckdb.DuckDBPyConnection, path: str) -> None:
    """Register a CSV or Parquet file as the `orders_raw` view, checking its columns."""
    reader = "read_parquet" if path.endswith(".parquet") else "read_csv"
    source = con.from_query(
        f"SELECT * FROM {reader}($path)",  # noqa: S608 - reader is one of two constants
        params={"path": path},
    )
    missing = set(ORDER_COLUMNS) - set(source.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    columns = ", ".join(f"CAST({name} AS {kind}) AS {name}" for name, kind in ORDER_COLUMNS.items())
    con.execute(
        f"CREATE OR REPLACE TABLE orders_raw AS SELECT {columns} FROM {reader}($path)",  # noqa: S608
        {"path": path},
    )


def build_features(
    con: duckdb.DuckDBPyConnection,
    cutoff: datetime,
    active_days: int = 180,
    table: str = "orders_raw",
) -> pd.DataFrame:
    """One row per customer who ordered in the `active_days` before the cutoff.

    Orders on or after the cutoff are never read.
    """
    if not table.isidentifier():
        raise ValueError("invalid table name")
    return con.execute(
        _SQL.format(table=table), {"cutoff": cutoff, "active_days": active_days}
    ).df()


def build_labels(con: duckdb.DuckDBPyConnection, cutoff: datetime, horizon_days: int) -> set[str]:
    """Customers who placed an order in the `horizon_days` starting at the cutoff."""
    rows = con.execute(
        """SELECT DISTINCT customer_id FROM orders_raw
        WHERE ordered_at >= $start AND ordered_at < $end
          AND quantity > 0 AND unit_price > 0 AND customer_id IS NOT NULL""",
        {"start": cutoff, "end": cutoff + timedelta(days=horizon_days)},
    ).fetchall()
    return {row[0] for row in rows}


def snapshot(
    con: duckdb.DuckDBPyConnection, cutoff: datetime, horizon_days: int, active_days: int = 180
) -> pd.DataFrame:
    """Features plus a `churned` column: 1 when no order follows within the horizon."""
    frame = build_features(con, cutoff, active_days)
    returned = build_labels(con, cutoff, horizon_days)
    frame["churned"] = (~frame["customer_id"].isin(returned)).astype(int)
    return frame


def last_order_time(con: duckdb.DuckDBPyConnection) -> datetime:
    row = con.execute("SELECT max(ordered_at) FROM orders_raw").fetchone()
    if row is None or row[0] is None:
        raise ValueError("no orders found")
    latest: datetime = row[0]
    return latest
