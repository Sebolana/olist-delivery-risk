import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.train_baselines import DROP_COLS, FEATURES_PATH, chronological_split

try:
    from sklearn.frozen import FrozenEstimator

    HAS_FROZEN_ESTIMATOR = True
except ImportError:
    HAS_FROZEN_ESTIMATOR = False


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "alert_rate": float(y_pred.mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_evaluation(features_path: Path = FEATURES_PATH) -> None:
    df = pd.read_parquet(features_path)
    train_df, val_df, test_df = chronological_split(df)

    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    num_cols = [c for c in feature_cols if is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train, y_train = train_df[feature_cols], train_df["is_late"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["is_late"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["is_late"].to_numpy()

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
    base_lr.fit(X_train, y_train)

    # Calibrate probabilities using validation split without refitting base_lr
    if HAS_FROZEN_ESTIMATOR:
        cal_lr = CalibratedClassifierCV(estimator=FrozenEstimator(base_lr), method="sigmoid")
    else:
        cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv="prefit")
    cal_lr.fit(X_val, y_val)

    val_prob_raw = base_lr.predict_proba(X_val)[:, 1]
    val_prob_cal = cal_lr.predict_proba(X_val)[:, 1]
    test_prob_raw = base_lr.predict_proba(X_test)[:, 1]
    test_prob_cal = cal_lr.predict_proba(X_test)[:, 1]

    print("=== 1. PROBABILITY CALIBRATION (LOGISTIC REGRESSION, C=0.1) ===")
    print(f"Val  Brier -> Uncalibrated: {brier_score_loss(y_val, val_prob_raw):.5f} | Calibrated: {brier_score_loss(y_val, val_prob_cal):.5f}")
    print(f"Test Brier -> Uncalibrated: {brier_score_loss(y_test, test_prob_raw):.5f} | Calibrated: {brier_score_loss(y_test, test_prob_cal):.5f}")
    print(f"Test PR-AUC: {average_precision_score(y_test, test_prob_cal):.5f} | Test ROC-AUC: {roc_auc_score(y_test, test_prob_cal):.5f}")

    # Choose threshold on VAL corresponding to top ~10% highest-risk orders
    top_10_thresh = float(np.quantile(val_prob_cal, 0.90))
    print(f"\n=== 2. THRESHOLD SELECTED ON VAL (TOP 10% RISK QUANTILE = {top_10_thresh:.4f}) ===")
    val_m = threshold_metrics(y_val, val_prob_cal, top_10_thresh)
    test_m = threshold_metrics(y_test, test_prob_cal, top_10_thresh)
    print(
        f"Val  -> alert_rate: {val_m['alert_rate']:.2%} | precision: {val_m['precision']:.2%} | "
        f"recall: {val_m['recall']:.2%} | f1: {val_m['f1']:.4f}"
    )
    print(
        f"Test -> alert_rate: {test_m['alert_rate']:.2%} | precision: {test_m['precision']:.2%} | "
        f"recall: {test_m['recall']:.2%} | f1: {test_m['f1']:.4f}"
    )

    # 3. Slice-by-slice error diagnostics on TEST
    slice_df = test_df[["is_same_state", "is_multi_seller"]].copy()
    slice_df["y_true"] = y_test
    slice_df["y_prob"] = test_prob_cal
    slice_df["y_pred"] = (test_prob_cal >= top_10_thresh).astype(int)
    slice_df["abs_err"] = np.abs(slice_df["y_true"] - slice_df["y_prob"])

    print("\n=== 3. TEST ERROR SLICES BY ROUTE (is_same_state) ===")
    for val_key, grp in slice_df.groupby("is_same_state"):
        print(
            f"is_same_state={val_key:<2} | n={len(grp):>5,} | actual_late={grp['y_true'].mean():.2%} | "
            f"mean_pred={grp['y_prob'].mean():.2%} | mae={grp['abs_err'].mean():.4f} | "
            f"recall@top10={recall_score(grp['y_true'], grp['y_pred'], zero_division=0):.2%}"
        )


if __name__ == "__main__":
    run_evaluation()