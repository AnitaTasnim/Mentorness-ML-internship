"""Time feature building on synthetic order lines: python scripts/benchmark.py 20000000"""

import sys
import time
from datetime import datetime

from retain.features import build_features, connect

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000
con = connect()
con.execute(
    """CREATE TABLE orders_raw AS
    SELECT 'c' || hash(i // 3 * 7) % ($rows // 20) AS customer_id, 'o' || i // 3 AS order_id,
           'p' || hash(i) % 100000 AS product_id,
           TIMESTAMP '2026-01-01' + to_seconds(hash(i // 3) % 31536000) AS ordered_at,
           1.0 + hash(i * 3) % 5 AS quantity, 1.0 + hash(i * 5) % 50 AS unit_price
    FROM range($rows) t(i)""",
    {"rows": rows},
)
start = time.perf_counter()
features = build_features(con, datetime(2027, 1, 1))
print(f"{rows:,} order lines, {len(features):,} customers: {time.perf_counter() - start:.1f} s")
