from pathlib import Path
import duckdb

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/orders_base.parquet")


def build_base_table(raw_dir: Path = RAW_DIR, out_path: Path = OUT_PATH) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")

    orders_p = (raw_dir / "olist_orders_dataset.csv").as_posix()
    items_p = (raw_dir / "olist_order_items_dataset.csv").as_posix()
    payments_p = (raw_dir / "olist_order_payments_dataset.csv").as_posix()
    customers_p = (raw_dir / "olist_customers_dataset.csv").as_posix()
    sellers_p = (raw_dir / "olist_sellers_dataset.csv").as_posix()
    products_p = (raw_dir / "olist_products_dataset.csv").as_posix()
    trans_p = (raw_dir / "product_category_name_translation.csv").as_posix()
    geo_p = (raw_dir / "olist_geolocation_dataset.csv").as_posix()

    sql = f"""
    COPY (
        WITH geo_dedup AS (
            -- Collapse ~1M rows to 1 centroid row per zip prefix to prevent fan-out
            SELECT
                geolocation_zip_code_prefix AS zip_prefix,
                MEDIAN(geolocation_lat) AS lat,
                MEDIAN(geolocation_lng) AS lng
            FROM read_csv_auto('{geo_p}')
            GROUP BY 1
        ),
        seller_enriched AS (
            SELECT
                s.seller_id,
                s.seller_zip_code_prefix,
                s.seller_city,
                s.seller_state,
                g.lat AS seller_lat,
                g.lng AS seller_lng
            FROM read_csv_auto('{sellers_p}') AS s
            LEFT JOIN geo_dedup AS g
                ON s.seller_zip_code_prefix = g.zip_prefix
        ),
        items_enriched AS (
            SELECT
                oi.order_id,
                oi.order_item_id,
                oi.product_id,
                oi.seller_id,
                oi.price,
                oi.freight_value,
                p.product_weight_g,
                (
                    COALESCE(p.product_length_cm, 0) *
                    COALESCE(p.product_height_cm, 0) *
                    COALESCE(p.product_width_cm, 0)
                ) AS item_volume_cm3,
                COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category_en,
                se.seller_state,
                se.seller_lat,
                se.seller_lng
            FROM read_csv_auto('{items_p}') AS oi
            LEFT JOIN read_csv_auto('{products_p}') AS p
                ON oi.product_id = p.product_id
            LEFT JOIN read_csv_auto('{trans_p}') AS t
                ON p.product_category_name = t.product_category_name
            LEFT JOIN seller_enriched AS se
                ON oi.seller_id = se.seller_id
        ),
        items_agg AS (
            -- Strictly 1 row per order_id
            SELECT
                order_id,
                COUNT(*) AS num_items,
                COUNT(DISTINCT product_id) AS num_unique_products,
                COUNT(DISTINCT seller_id) AS num_sellers,
                SUM(price) AS total_item_price,
                SUM(freight_value) AS total_freight_value,
                SUM(COALESCE(product_weight_g, 0)) AS total_weight_g,
                SUM(item_volume_cm3) AS total_volume_cm3,
                MODE(category_en) AS primary_category,
                MODE(seller_state) AS primary_seller_state,
                AVG(seller_lat) AS avg_seller_lat,
                AVG(seller_lng) AS avg_seller_lng
            FROM items_enriched
            GROUP BY 1
        ),
        payments_agg AS (
            -- Strictly 1 row per order_id
            SELECT
                order_id,
                COUNT(*) AS num_payment_entries,
                SUM(payment_value) AS total_payment_value,
                MAX(payment_installments) AS max_installments,
                MODE(payment_type) AS primary_payment_type
            FROM read_csv_auto('{payments_p}')
            GROUP BY 1
        ),
        customer_enriched AS (
            SELECT
                c.customer_id,
                c.customer_unique_id,
                c.customer_zip_code_prefix,
                c.customer_city,
                c.customer_state,
                g.lat AS customer_lat,
                g.lng AS customer_lng
            FROM read_csv_auto('{customers_p}') AS c
            LEFT JOIN geo_dedup AS g
                ON c.customer_zip_code_prefix = g.zip_prefix
        )
        SELECT
            o.order_id,
            ce.customer_unique_id,
            o.order_purchase_timestamp,
            o.order_approved_at,
            o.order_estimated_delivery_date,
            -- Target defined only for delivered orders with complete timestamps
            CASE
                WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1
                ELSE 0
            END AS is_late,
            -- Customer & seller context available at approval time
            ce.customer_state,
            ce.customer_lat,
            ce.customer_lng,
            ia.num_items,
            ia.num_unique_products,
            ia.num_sellers,
            ia.total_item_price,
            ia.total_freight_value,
            ia.total_weight_g,
            ia.total_volume_cm3,
            ia.primary_category,
            ia.primary_seller_state,
            ia.avg_seller_lat,
            ia.avg_seller_lng,
            pa.num_payment_entries,
            pa.total_payment_value,
            pa.max_installments,
            pa.primary_payment_type
        FROM read_csv_auto('{orders_p}') AS o
        INNER JOIN items_agg AS ia
            ON o.order_id = ia.order_id
        LEFT JOIN payments_agg AS pa
            ON o.order_id = pa.order_id
        LEFT JOIN customer_enriched AS ce
            ON o.customer_id = ce.customer_id
        WHERE o.order_status = 'delivered'
          AND o.order_approved_at IS NOT NULL
          AND o.order_delivered_customer_date IS NOT NULL
          AND o.order_estimated_delivery_date IS NOT NULL
    ) TO '{out_path.as_posix()}' (FORMAT PARQUET);
    """

    con.execute(sql)

    row_count, late_count, late_pct = con.execute(f"""
        SELECT
            COUNT(*),
            SUM(is_late),
            ROUND(100.0 * AVG(is_late), 2)
        FROM read_parquet('{out_path.as_posix()}')
    """).fetchone()

    print(f"Saved {out_path} | rows: {row_count:,} | late: {int(late_count):,} ({late_pct}%)")
    return out_path


if __name__ == "__main__":
    build_base_table()