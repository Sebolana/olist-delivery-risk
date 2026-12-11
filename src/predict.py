import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.train_baselines import DROP_COLS, FEATURES_PATH, chronological_split

try:
    from sklearn.frozen import FrozenEstimator

    HAS_FROZEN_ESTIMATOR = True
except ImportError:
    HAS_FROZEN_ESTIMATOR = False


def score_test_orders(features_path: Path = FEATURES_PATH, top_n: int = 10) -> pd.DataFrame:
    df = pd.read_parquet(features_path)
    train_df, val_df, test_df = chronological_split(df)

    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    num_cols = [c for c in feature_cols if is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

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

    base_lr = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000, C=0.1)),
    ])
    base_lr.fit(train_df[feature_cols], train_df["is_late"].to_numpy())

    if HAS_FROZEN_ESTIMATOR:
        cal_lr = CalibratedClassifierCV(estimator=FrozenEstimator(base_lr), method="sigmoid")
    else:
        cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv="prefit")
    cal_lr.fit(val_df[feature_cols], val_df["is_late"].to_numpy())

    scored = test_df[["order_id", "order_approved_at", "customer_state", "primary_seller_state", "is_late"]].copy()
    scored["predicted_late_prob"] = cal_lr.predict_proba(test_df[feature_cols])[:, 1]
    scored = scored.sort_values("predicted_late_prob", ascending=False).reset_index(drop=True)

    print(f"=== TOP {top_n} HIGHEST-RISK TEST ORDERS ===")
    print(scored.head(top_n).to_string(index=False))
    return scored


if __name__ == "__main__":
    score_test_orders()