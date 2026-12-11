from pathlib import Path
import pandas as pd
import pytest

PARQUET_PATH = Path("data/processed/orders_base.parquet")

FORBIDDEN_LEAKAGE_COLS = {
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "order_status",
    "review_id",
    "review_score",
    "review_comment_message",
    "review_comment_title",
}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    if not PARQUET_PATH.exists():
        pytest.skip(f"{PARQUET_PATH} not found. Run src/build_base_table.py first.")
    return pd.read_parquet(PARQUET_PATH)


def test_non_empty_and_expected_scale(df: pd.DataFrame) -> None:
    assert len(df) > 90_000, f"Expected >90,000 delivered orders, got {len(df)}"


def test_order_id_is_unique_grain(df: pd.DataFrame) -> None:
    assert "order_id" in df.columns
    assert df["order_id"].isna().sum() == 0
    assert df["order_id"].nunique() == len(df), "Duplicate order_id detected; grain is broken!"


def test_target_is_binary_and_plausible(df: pd.DataFrame) -> None:
    assert "is_late" in df.columns
    assert df["is_late"].isna().sum() == 0
    assert set(df["is_late"].unique()).issubset({0, 1})

    late_rate = df["is_late"].mean()
    assert 0.04 <= late_rate <= 0.15, f"Unexpected late rate: {late_rate:.4f}"


def test_timestamps_are_chronologically_valid(df: pd.DataFrame) -> None:
    purchased = pd.to_datetime(df["order_purchase_timestamp"])
    approved = pd.to_datetime(df["order_approved_at"])
    estimated = pd.to_datetime(df["order_estimated_delivery_date"])

    assert approved.isna().sum() == 0
    assert (approved >= purchased).all(), "Found orders approved before purchase timestamp!"

    inverted_est_rate = (estimated < approved).mean()
    assert inverted_est_rate < 0.01, (
        f"Too many orders have estimated delivery before approval: {inverted_est_rate:.2%}"
    )

def test_no_post_delivery_leakage_columns(df: pd.DataFrame) -> None:
    leaked = FORBIDDEN_LEAKAGE_COLS.intersection(set(df.columns))
    assert not leaked, f"Forbidden leakage columns present in base table: {leaked}"


def test_core_numeric_features_non_negative(df: pd.DataFrame) -> None:
    assert (df["num_items"] >= 1).all()
    assert (df["total_item_price"] >= 0).all()
    assert (df["total_freight_value"] >= 0).all()