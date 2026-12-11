from pathlib import Path
import duckdb

RAW_DIR = Path("data/raw")

TABLES = {
    "orders": ("olist_orders_dataset.csv", ["order_id"]),
    "order_items": ("olist_order_items_dataset.csv", ["order_id", "order_item_id"]),
    "order_payments": ("olist_order_payments_dataset.csv", ["order_id", "payment_sequential"]),
    "order_reviews": ("olist_order_reviews_dataset.csv", ["review_id"]),
    "customers": ("olist_customers_dataset.csv", ["customer_id"]),
    "sellers": ("olist_sellers_dataset.csv", ["seller_id"]),
    "products": ("olist_products_dataset.csv", ["product_id"]),
    "category_translation": ("product_category_name_translation.csv", ["product_category_name"]),
    "geolocation": ("olist_geolocation_dataset.csv", ["geolocation_zip_code_prefix"]),
}


def run_schema_audit(raw_dir: Path = RAW_DIR) -> None:
    con = duckdb.connect(database=":memory:")

    print("=== 1. TABLE ROW COUNTS & KEY UNIQUENESS ===")
    for name, (filename, pk_cols) in TABLES.items():
        path = raw_dir / filename
        if not path.exists():
            print(f"[MISSING] {path}")
            continue

        pk_expr = ", ".join(pk_cols)
        query = f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT ({pk_expr})) AS distinct_keys
            FROM read_csv_auto('{path.as_posix()}')
        """
        total_rows, distinct_keys = con.execute(query).fetchone()
        status = "OK (Unique)" if total_rows == distinct_keys else f"DUPLICATES ({total_rows - distinct_keys:,})"
        print(f"{name:<22} | rows: {total_rows:>9,} | distinct({pk_expr}): {distinct_keys:>9,} | {status}")

    orders_path = (raw_dir / "olist_orders_dataset.csv").as_posix()

    print("\n=== 2. ORDER STATUS BREAKDOWN ===")
    status_df = con.execute(f"""
        SELECT
            order_status,
            COUNT(*) AS order_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_orders,
            SUM(CASE WHEN order_approved_at IS NULL THEN 1 ELSE 0 END) AS missing_approved_at,
            SUM(CASE WHEN order_delivered_customer_date IS NULL THEN 1 ELSE 0 END) AS missing_delivered_at
        FROM read_csv_auto('{orders_path}')
        GROUP BY order_status
        ORDER BY order_count DESC
    """).df()
    print(status_df.to_string(index=False))

    print("\n=== 3. TARGET PREVALENCE & MONTHLY DRIFT (DELIVERED ORDERS) ===")
    drift_df = con.execute(f"""
        SELECT
            DATE_TRUNC('month', order_approved_at)::DATE AS approval_month,
            COUNT(*) AS delivered_orders,
            SUM(CASE WHEN order_delivered_customer_date > order_estimated_delivery_date THEN 1 ELSE 0 END) AS late_orders,
            ROUND(
                100.0 * AVG(CASE WHEN order_delivered_customer_date > order_estimated_delivery_date THEN 1.0 ELSE 0.0 END),
                2
            ) AS late_rate_pct
        FROM read_csv_auto('{orders_path}')
        WHERE order_status = 'delivered'
          AND order_approved_at IS NOT NULL
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
        GROUP BY 1
        ORDER BY 1
    """).df()
    print(drift_df.to_string(index=False))


if __name__ == "__main__":
    run_schema_audit()