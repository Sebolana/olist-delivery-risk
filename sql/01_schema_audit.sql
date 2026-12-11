
-- =========================================================
-- OLIST DELIVERY RISK
-- 01: SCHEMA AUDIT
-- =========================================================

-- 1. CUSTOMERS
SELECT
    'customers' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT customer_id) AS distinct_keys,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS null_keys
FROM read_csv_auto('data/raw/olist_customers_dataset.csv')

UNION ALL

-- 2. GEOLOCATION
-- No guaranteed primary key: inspect exact duplicate records.
SELECT
    'geolocation' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT (
        geolocation_zip_code_prefix,
        geolocation_lat,
        geolocation_lng,
        geolocation_city,
        geolocation_state
    )) AS distinct_keys,
    COUNT(*) FILTER (
        WHERE geolocation_zip_code_prefix IS NULL
    ) AS null_keys
FROM read_csv_auto('data/raw/olist_geolocation_dataset.csv')

UNION ALL

-- 3. ORDER ITEMS (composite key)
SELECT
    'order_items' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT (order_id, order_item_id)) AS distinct_keys,
    COUNT(*) FILTER (
        WHERE order_id IS NULL OR order_item_id IS NULL
    ) AS null_keys
FROM read_csv_auto('data/raw/olist_order_items_dataset.csv')

UNION ALL

-- 4. PAYMENTS (composite key)
SELECT
    'payments' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT (order_id, payment_sequential)) AS distinct_keys,
    COUNT(*) FILTER (
        WHERE order_id IS NULL OR payment_sequential IS NULL
    ) AS null_keys
FROM read_csv_auto('data/raw/olist_order_payments_dataset.csv')

UNION ALL

-- 5. REVIEWS (candidate key: review_id)
SELECT
    'reviews' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT review_id) AS distinct_keys,
    COUNT(*) FILTER (WHERE review_id IS NULL) AS null_keys
FROM read_csv_auto('data/raw/olist_order_reviews_dataset.csv')

UNION ALL

-- 6. ORDERS
SELECT
    'orders' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT order_id) AS distinct_keys,
    COUNT(*) FILTER (WHERE order_id IS NULL) AS null_keys
FROM read_csv_auto('data/raw/olist_orders_dataset.csv')

UNION ALL

-- 7. PRODUCTS
SELECT
    'products' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT product_id) AS distinct_keys,
    COUNT(*) FILTER (WHERE product_id IS NULL) AS null_keys
FROM read_csv_auto('data/raw/olist_products_dataset.csv')

UNION ALL

-- 8. SELLERS
SELECT
    'sellers' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT seller_id) AS distinct_keys,
    COUNT(*) FILTER (WHERE seller_id IS NULL) AS null_keys
FROM read_csv_auto('data/raw/olist_sellers_dataset.csv')

UNION ALL

-- 9. CATEGORY TRANSLATION
SELECT
    'category_translation' AS dataset,
    COUNT(*) AS row_count,
    COUNT(DISTINCT product_category_name) AS distinct_keys,
    COUNT(*) FILTER (
        WHERE product_category_name IS NULL
    ) AS null_keys
FROM read_csv_auto('data/raw/product_category_name_translation.csv');
