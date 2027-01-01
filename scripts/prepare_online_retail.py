"""Convert the UCI Online Retail CSV to the order format used by `retain`."""

import argparse

import duckdb

SQL = """
COPY (
    SELECT CustomerID AS customer_id, InvoiceNo AS order_id, StockCode AS product_id,
           strptime(InvoiceDate, '%m/%d/%Y %H:%M') AS ordered_at,
           CAST(Quantity AS DOUBLE) AS quantity, CAST(UnitPrice AS DOUBLE) AS unit_price
    FROM read_csv($source, all_varchar = true)
    WHERE CustomerID IS NOT NULL
      AND regexp_matches(StockCode, '^[0-9]{5}')  -- drops postage, fees and adjustments
) TO '{target}' (FORMAT parquet)
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    duckdb.connect().execute(
        SQL.replace("{target}", args.target.replace("'", "''")), {"source": args.source}
    )
