"""Phase 5: shared scoring + the naive baseline every model must beat.

The baseline is persistence: predict that a metric 24h from now equals its
current value (`<metric>_value` in X). That's exactly what the brief calls
"value 24h ago" -- from the forecast target's point of view, the most recent
known value *is* the value 24h before the thing being predicted.
"""
from __future__ import annotations

import numpy as np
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


def to_circular_components(degrees: pd.Series) -> tuple[pd.Series, pd.Series]:
    """0-360 degree series -> (sin, cos). Every circular-data family
    (wind_direction) trains two plain regressions against these components
    instead of one regression against raw degrees -- a model predicting
    359 when the truth is 1 would otherwise look like it missed by 358."""
    radians = np.deg2rad(degrees.astype(float))
    return np.sin(radians), np.cos(radians)


def from_circular_components(sin_vals, cos_vals):
    """Inverse of to_circular_components: reconstruct 0-360 degrees via
    atan2, wrapped positive."""
    return np.degrees(np.arctan2(np.asarray(sin_vals), np.asarray(cos_vals))) % 360


def circular_diff_degrees(a_deg, b_deg):
    """Smallest signed a-b difference in degrees, wrapped to [-180, 180]."""
    return (np.asarray(a_deg, dtype=float) - np.asarray(b_deg, dtype=float) + 180) % 360 - 180


def circular_score(y_true_deg: pd.Series, y_pred_deg: pd.Series) -> dict | None:
    """RMSE/MAE/R^2 analogs for circular (degree) data: every difference is
    the wrapped angular difference, not plain subtraction, and R^2's
    "total variance" baseline is each point's wrapped distance from the
    *circular* mean of the true values (a plain arithmetic mean of degrees
    is meaningless across the 0/360 seam -- see the EDA notebook's
    naive-vs-circular-mean finding, 208.6deg vs the correct 359.7deg)."""
    paired = pd.DataFrame({"true": y_true_deg, "pred": y_pred_deg}).dropna()
    if paired.empty:
        return None
    diff = circular_diff_degrees(paired["pred"], paired["true"])
    rmse = float(np.sqrt((diff ** 2).mean()))
    mae = float(np.abs(diff).mean())

    true_rad = np.deg2rad(paired["true"].astype(float))
    circ_mean_deg = float(np.degrees(np.arctan2(np.sin(true_rad).mean(), np.cos(true_rad).mean())) % 360)
    ss_res = float((diff ** 2).sum())
    ss_tot = float((circular_diff_degrees(paired["true"], circ_mean_deg) ** 2).sum())
    r2 = (1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n": len(paired)}


if __name__ == "__main__":
    from training.data import load_train_val_test

    data = load_train_val_test()
    for split in ["val", "test"]:
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        pred = baseline_predict(X)
        print(f"--- baseline on {split} ---")
        print(score_long(y, pred, "baseline", split).to_string(index=False))
