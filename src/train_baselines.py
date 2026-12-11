from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES_PATH = Path("data/processed/orders_features.parquet")

DROP_COLS = {
    "order_id",
    "customer_unique_id",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
    "is_late",
}


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values(["order_approved_at", "order_id"]).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    assert train_df["order_approved_at"].max() <= val_df["order_approved_at"].min()
    assert val_df["order_approved_at"].max() <= test_df["order_approved_at"].min()
    return train_df, val_df, test_df


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def run_baselines(features_path: Path = FEATURES_PATH) -> None:
    df = pd.read_parquet(features_path)
    train_df, val_df, test_df = chronological_split(df)

    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    
    from pandas.api.types import is_numeric_dtype
    num_cols = [c for c in feature_cols if is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train, y_train = train_df[feature_cols], train_df["is_late"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["is_late"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["is_late"].to_numpy()

    print(
        f"Split sizes -> Train: {len(train_df):,} (late {y_train.mean():.2%}) | "
        f"Val: {len(val_df):,} (late {y_val.mean():.2%}) | "
        f"Test: {len(test_df):,} (late {y_test.mean():.2%})"
    )
    print(
        f"Date ranges -> Train: {train_df['order_approved_at'].min().date()} to {train_df['order_approved_at'].max().date()} | "
        f"Val: {val_df['order_approved_at'].min().date()} to {val_df['order_approved_at'].max().date()} | "
        f"Test: {test_df['order_approved_at'].min().date()} to {test_df['order_approved_at'].max().date()}"
    )

    rows = []

    # 1. Dummy baseline
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    for split_name, X_s, y_s in [("val", X_val, y_val), ("test", X_test, y_test)]:
        m = evaluate_probs(y_s, dummy.predict_proba(X_s)[:, 1])
        rows.append({"model": "Dummy (Prior)", "split": split_name, **m})

    # 2. Logistic Regression pipeline (fit strictly on train)
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )
    logreg = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    logreg.fit(X_train, y_train)
    for split_name, X_s, y_s in [("val", X_val, y_val), ("test", X_test, y_test)]:
        m = evaluate_probs(y_s, logreg.predict_proba(X_s)[:, 1])
        rows.append({"model": "Logistic Regression", "split": split_name, **m})

    # 3. LightGBM baseline
    X_train_lgb = X_train.copy()
    X_val_lgb = X_val.copy()
    X_test_lgb = X_test.copy()
    for c in cat_cols:
        X_train_lgb[c] = X_train_lgb[c].astype("category")
        X_val_lgb[c] = X_val_lgb[c].astype("category")
        X_test_lgb[c] = X_test_lgb[c].astype("category")

    lgbm = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train_lgb, y_train)
    for split_name, X_s, y_s in [("val", X_val_lgb, y_val), ("test", X_test_lgb, y_test)]:
        m = evaluate_probs(y_s, lgbm.predict_proba(X_s)[:, 1])
        rows.append({"model": "LightGBM", "split": split_name, **m})

    results_df = pd.DataFrame(rows)
    print("\n=== BASELINE MODEL RESULTS ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    run_baselines()