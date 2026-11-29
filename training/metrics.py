"""Phase 5: shared scoring + the naive baseline every model must beat.

The baseline is persistence: predict that a metric 24h from now equals its
current value (`<metric>_value` in X). That's exactly what the brief calls
"value 24h ago" -- from the forecast target's point of view, the most recent
known value *is* the value 24h before the thing being predicted.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common.config import METRICS


def baseline_predict(X: pd.DataFrame) -> pd.DataFrame:
    """Persistence baseline: target_<metric> predicted as <metric>_value."""
    return pd.DataFrame({f"target_{m}": X[f"{m}_value"] for m in METRICS})


def score(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> pd.DataFrame:
    """Per-metric RMSE/MAE/R^2. Rows missing in either frame are dropped
    (keeps this safe to call on predictions that skip some metrics)."""
    rows = []
    for m in METRICS:
        col = f"target_{m}"
        if col not in y_true.columns or col not in y_pred.columns:
            continue
        paired = pd.DataFrame({"true": y_true[col], "pred": y_pred[col]}).dropna()
        if paired.empty:
            continue
        rmse = mean_squared_error(paired["true"], paired["pred"]) ** 0.5
        mae = mean_absolute_error(paired["true"], paired["pred"])
        r2 = r2_score(paired["true"], paired["pred"])
        rows.append({"metric": m, "rmse": rmse, "mae": mae, "r2": r2, "n": len(paired)})
    return pd.DataFrame(rows)


def score_long(y_true: pd.DataFrame, y_pred: pd.DataFrame, model_name: str, split: str) -> pd.DataFrame:
    """`score()` output with `model` and `split` columns added, for
    stacking every model family's results into one comparison table."""
    df = score(y_true, y_pred)
    df.insert(0, "split", split)
    df.insert(0, "model", model_name)
    return df


if __name__ == "__main__":
    from training.data import load_train_val_test

    data = load_train_val_test()
    for split in ["val", "test"]:
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        pred = baseline_predict(X)
        print(f"--- baseline on {split} ---")
        print(score_long(y, pred, "baseline", split).to_string(index=False))
