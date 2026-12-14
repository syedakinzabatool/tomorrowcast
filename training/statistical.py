"""Phase 5: statistical model family -- one SARIMAX per metric ("sarimax").

Unlike the classical/deep families, SARIMAX is a pure univariate time-series
model: it doesn't consume the engineered X feature set at all, only each
metric's own `<metric>_value` hourly history. Each series gets its own
model, fit once on train.

Order
-----
order=(1,0,0), seasonal_order=(0,1,1,24) for every metric: an AR(1) on top
of a daily (lag-24) seasonal difference with a seasonal MA(1) -- i.e. model
the day-over-day change at each hour-of-day, smoothed by a short-memory AR
term. Hourly weather/AQI data has an obvious diurnal cycle, so seasonal
differencing at period 24 is the natural way to remove it rather than
trying to fit it with a handful of seasonal AR terms. A small grid check
against several alternatives (plain seasonal AR, seasonal MA(2), extra
non-seasonal AR terms) on a validation subset showed this config was the
best uniform choice across metrics without blowing up fit time -- we didn't
grid-search per metric, in line with the "a few minutes total" budget.

Walk-forward evaluation
------------------------
We never refit. After fitting on train we walk forward through val then
test *in order*, one observation at a time:
  1. `results = results.extend([new_observation])` -- folds in the one new
     true value, updating the Kalman filter state only (no refit, and
     critically no re-filtering of all prior history the way
     `append(refit=False)` does -- `extend` discards/replaces the old
     results object and is O(new data) instead of O(all data so far), which
     benchmarked ~100x faster here: ~9ms/step vs ~1.16s/step. Verified
     numerically identical to `append(refit=False)` on a subset first).
  2. `results.get_forecast(steps=24).predicted_mean.iloc[-1]` -- a genuine
     24-steps-ahead forecast made from data available only up to and
     including this observation's timestamp, i.e. exactly what's available
     at the real forecast origin for that row's target (no lookahead).
val and test are walked as one continuous sequence (test continues the
state left off by val) since the splits are contiguous hourly with no gap.

Run as a script: `.venv/Scripts/python.exe -m training.statistical`
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

from common.config import METRICS
from training.data import load_train_val_test
from training.metrics import circular_score, from_circular_components, score_long

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models" / "statistical"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

ORDER = (1, 0, 0)
SEASONAL_ORDER = (0, 1, 1, 24)


def _real_timestamps(X: pd.DataFrame) -> pd.DatetimeIndex:
    """The actual (tz-naive) timestamps present in `X`, in row order.
    Forced to nanosecond resolution: a live `fg.read()` from Hopsworks
    hands back microsecond-resolution timestamps, while the cached
    training parquet (and the index every saved SARIMAX model was fit on)
    is nanosecond -- statsmodels' `extend()` index check treats those as
    genuinely different indexes even when the values match, so agent-side
    inference would otherwise fail every time against a freshly-read
    DataFrame."""
    return pd.DatetimeIndex(
        pd.to_datetime(X["timestamp"], utc=True).dt.tz_localize(None)
    ).astype("datetime64[ns]")


def _hourly_series(X: pd.DataFrame, col: str) -> pd.Series:
    """`<metric>_value` as an hourly-freq Series with a plain (tz-naive)
    DatetimeIndex -- SARIMAX needs a regular frequency to forecast steps
    ahead and to let `extend` know the new data picks up right after.
    `asfreq` inserts a NaN row for any hour missing from `X` (e.g. the
    known isolated 2026-10-04 gap in lahore_engineered_features) -- that's
    fine, SARIMAX/Kalman filtering treats a missing observation as "skip
    the update, keep the state prediction" rather than erroring, so we
    feed it through `extend` like any other hour and drop the
    corresponding prediction afterward (see `_walk_forward`)."""
    ts = _real_timestamps(X)
    s = X[col].copy()
    s.index = ts
    return s.asfreq("h")


def _walk_forward(results, series: pd.Series, real_timestamps: pd.DatetimeIndex) -> tuple[list[float], object]:
    """Feed `series` in one observation at a time via `extend` (no refit,
    no re-filtering prior history) and record a 24-steps-ahead forecast
    made right after each new point is folded in. `series` may be longer
    than `real_timestamps` (asfreq-inserted gap hours) -- those steps are
    still walked through (so the Kalman filter's state correctly accounts
    for the time gap) but their predictions are dropped before returning,
    so the result lines up 1:1 with `real_timestamps`/y_val/y_test."""
    preds = []
    cur = results
    for i in range(len(series)):
        cur = cur.extend(series.iloc[i : i + 1])
        preds.append(cur.get_forecast(steps=24).predicted_mean.iloc[-1])
    preds_series = pd.Series(preds, index=series.index)
    return list(preds_series.reindex(real_timestamps)), cur


def train_and_score() -> tuple[pd.DataFrame, dict[str, object]]:
    data = load_train_val_test()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    models: dict[str, object] = {}
    pred_val: dict[str, list[float]] = {}
    pred_test: dict[str, list[float]] = {}
    val_r2s: dict[str, float] = {}
    fit_times: dict[str, float] = {}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for metric in METRICS:
            col = f"{metric}_value"
            target = f"target_{metric}"

            s_train = _hourly_series(X_train, col)
            s_val = _hourly_series(X_val, col)
            s_test = _hourly_series(X_test, col)

            t0 = time.time()
            mod = SARIMAX(
                s_train,
                order=ORDER,
                seasonal_order=SEASONAL_ORDER,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            results = mod.fit(disp=False)
            fit_times[metric] = time.time() - t0

            val_preds, results = _walk_forward(results, s_val, _real_timestamps(X_val))
            test_preds, results = _walk_forward(results, s_test, _real_timestamps(X_test))

            pred_val[target] = val_preds
            pred_test[target] = test_preds
            val_r2s[metric] = r2_score(y_val[target].values, val_preds)
            models[metric] = results

            results.save(str(MODELS_DIR / f"{metric}.pkl"))

        # Wind direction (circular): two SARIMAX models, one per already-
        # engineered wind_direction_sin/cos feature column (the same
        # cyclical encoding used elsewhere as a model input) -- forecast
        # each forward the same way, then recombine via atan2 and score
        # with circular_score instead of plain R^2, which would wrongly
        # treat a 359->1 wraparound as a huge miss.
        wd_pred_val_comp: dict[str, list[float]] = {}
        wd_pred_test_comp: dict[str, list[float]] = {}
        t0 = time.time()
        for comp in ("sin", "cos"):
            col = f"wind_direction_{comp}"
            s_train = _hourly_series(X_train, col)
            s_val = _hourly_series(X_val, col)
            s_test = _hourly_series(X_test, col)

            mod = SARIMAX(
                s_train, order=ORDER, seasonal_order=SEASONAL_ORDER,
                enforce_stationarity=False, enforce_invertibility=False,
            )
            results = mod.fit(disp=False)
            val_preds, results = _walk_forward(results, s_val, _real_timestamps(X_val))
            test_preds, results = _walk_forward(results, s_test, _real_timestamps(X_test))
            wd_pred_val_comp[comp] = val_preds
            wd_pred_test_comp[comp] = test_preds
            results.save(str(MODELS_DIR / f"wind_direction_{comp}.pkl"))
        fit_times["wind_direction"] = time.time() - t0

    wd_val_deg = from_circular_components(wd_pred_val_comp["sin"], wd_pred_val_comp["cos"])
    wd_test_deg = from_circular_components(wd_pred_test_comp["sin"], wd_pred_test_comp["cos"])
    wd_val_score = circular_score(y_val["target_wind_direction"], wd_val_deg)
    wd_test_score = circular_score(y_test["target_wind_direction"], wd_test_deg)
    val_r2s["wind_direction"] = wd_val_score["r2"]

    yv_pred = pd.DataFrame(pred_val, index=y_val.index)
    yte_pred = pd.DataFrame(pred_test, index=y_test.index)

    frames = [
        score_long(y_val, yv_pred, "sarimax", "val"),
        score_long(y_test, yte_pred, "sarimax", "test"),
        pd.DataFrame([{"model": "sarimax", "split": "val", "metric": "wind_direction", **wd_val_score}]),
        pd.DataFrame([{"model": "sarimax", "split": "test", "metric": "wind_direction", **wd_test_score}]),
    ]
    metrics_df = pd.concat(frames, ignore_index=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_DIR / "statistical.csv", index=False)

    return metrics_df, {"models": models, "val_r2s": val_r2s, "fit_times": fit_times}


def main() -> None:
    t0 = time.time()
    print(f"Training SARIMAX{ORDER}x{SEASONAL_ORDER} per metric on train, "
          f"walking forward through val+test...")
    metrics_df, extra = train_and_score()
    total_elapsed = time.time() - t0

    baseline_val_r2 = {
        "temperature": 0.57, "humidity": 0.72, "uv_index": 0.92,
        "aqi": -0.08, "precipitation": -0.78, "wind": -0.51,
    }

    print("\n=== Per-metric val/test comparison (sarimax vs. persistence baseline) ===")
    for metric in METRICS:
        r2 = extra["val_r2s"][metric]
        baseline_r2 = baseline_val_r2[metric]
        beat = "BEATS baseline" if r2 > baseline_r2 else "below baseline"
        sub = metrics_df[metrics_df["metric"] == metric]
        print(f"\n-- {metric} -- sarimax val R2={r2:.3f} vs baseline val R2={baseline_r2:.3f} ({beat}); "
              f"fit time={extra['fit_times'][metric]:.1f}s")
        print(sub.to_string(index=False))

    wd_sub = metrics_df[metrics_df["metric"] == "wind_direction"]
    print(f"\n-- wind_direction (circular) -- sarimax val R2={extra['val_r2s']['wind_direction']:.3f}; "
          f"fit time={extra['fit_times']['wind_direction']:.1f}s")
    print(wd_sub.to_string(index=False))

    print(f"\nTotal runtime: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
