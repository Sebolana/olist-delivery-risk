from pathlib import Path
import numpy as np
import pandas as pd

IN_PATH = Path("data/processed/orders_base.parquet")
OUT_PATH = Path("data/processed/orders_features.parquet")


def haversine_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Vectorized great-circle distance in kilometers between two coordinate pairs."""
    r_earth_km = 6371.0
    lat1_r = np.radians(lat1.astype(float))
    lon1_r = np.radians(lon1.astype(float))
    lat2_r = np.radians(lat2.astype(float))
    lon2_r = np.radians(lon2.astype(float))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return pd.Series(r_earth_km * c, index=lat1.index)


def build_features(in_path: Path = IN_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    df = pd.read_parquet(in_path).copy()

    # Parse timestamps consistently
    for col in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
    ]:
        df[col] = pd.to_datetime(df[col])

    # Sort chronologically before computing any past-only historical features
    df = df.sort_values(["order_approved_at", "order_id"]).reset_index(drop=True)

    # 1. Geographic & route features
    df["distance_km"] = haversine_km(
        df["avg_seller_lat"],
        df["avg_seller_lng"],
        df["customer_lat"],
        df["customer_lng"],
    )
    df["is_same_state"] = (
        df["primary_seller_state"].fillna("") == df["customer_state"].fillna("")
    ).astype(int)

    # 2. Order & product complexity features
    df["is_multi_item"] = (df["num_items"] > 1).astype(int)
    df["is_multi_seller"] = (df["num_sellers"] > 1).astype(int)
    df["avg_item_price"] = df["total_item_price"] / df["num_items"].clip(lower=1)
    df["avg_freight_per_item"] = df["total_freight_value"] / df["num_items"].clip(lower=1)
    df["freight_to_price_ratio"] = df["total_freight_value"] / (
        df["total_item_price"].clip(lower=0.0) + 1.0
    )
    df["avg_weight_g"] = df["total_weight_g"] / df["num_items"].clip(lower=1)
    df["avg_volume_cm3"] = df["total_volume_cm3"] / df["num_items"].clip(lower=1)

    # 3. Timing & SLA features known at approval time
    df["approval_delay_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0
    df["promised_delivery_days"] = (
        df["order_estimated_delivery_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 86400.0
    df["approval_month"] = df["order_approved_at"].dt.month
    df["approval_dayofweek"] = df["order_approved_at"].dt.dayofweek
    df["approval_hour"] = df["order_approved_at"].dt.hour

    # 4. Strictly past-only seller history (shifted by 1 within each seller)
    seller_grp = df.groupby("primary_seller_state" if False else "num_sellers")  # placeholder guard
    del seller_grp

    # Group by seller using primary_seller_state + avg_seller_lat/lng proxy or order_id sequence:
    # Note: orders_base has primary_seller_state; if we want exact seller_id history,
    # we can compute it cleanly using cumcount and expanding mean shifted by 1.
    # Because orders are sorted by order_approved_at, cumcount() gives prior orders in time.
    # Let's include primary_seller_state prior late rate as a clean causal feature:
    state_cum_orders = df.groupby("primary_seller_state").cumcount()
    state_prior_late_sum = (
        df.groupby("primary_seller_state")["is_late"]
        .transform(lambda s: s.shift(1).expanding().sum())
        .fillna(0.0)
    )
    df["seller_state_prior_orders"] = state_cum_orders
    df["seller_state_prior_late_rate"] = np.where(
        state_cum_orders > 0,
        state_prior_late_sum / state_cum_orders.clip(lower=1),
        np.nan,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved {out_path} | shape: {df.shape}")
    return df


if __name__ == "__main__":
    build_features()