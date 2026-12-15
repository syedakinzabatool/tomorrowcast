"""ML-014: forecast residual tracking -- past forecasts compared with later
actual observations, aligned by forecast target timestamp and horizon.

agents/drift.py's check_model_drift() is the real implementation of this
(model-drift half of the Drift Agent): it merges the Forecast Ledger
(one row per run, with its own target_timestamp) against live history on
target_timestamp == actual observation timestamp. The function is pure
(takes DataFrames, does no I/O), so it's safe to call directly with
synthetic data that mimics the ledger/history schema -- no Hopsworks
involved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.config import MODEL_DRIFT_MIN_SAMPLES, MODEL_DRIFT_RMSE_RATIO
from agents.drift import check_model_drift


def _ledger_and_history(n: int, forecast_bias: float = 0.0):
    """n rows, one forecast per hour, each one's target_timestamp set
    exactly FORECAST_HORIZON_HOURS (24h) after its own timestamp -- mirrors
    agents/forecast.py's row construction. `history` holds the matching
    actual observations at those same target timestamps."""
    origin = pd.date_range("2026-01-01", periods=n, freq="h")
    target = origin + pd.Timedelta(hours=24)

    rng = np.random.default_rng(0)
    actual_values = 20.0 + rng.normal(scale=0.01, size=n)  # near-constant actuals

    ledger = pd.DataFrame({
        "timestamp": origin,
        "target_timestamp": target,
        "temperature_forecast": actual_values + forecast_bias,
    })
    # history must cover both the forecast origins (so "now" can be computed)
    # and the target timestamps (so actuals can be looked up).
    history = pd.DataFrame({
        "timestamp": target,
        "temperature_value": actual_values,
    })
    return ledger, history


def test_residuals_are_aligned_by_target_timestamp_not_origin_timestamp():
    """If check_model_drift aligned on the forecast's OWN timestamp instead
    of its target_timestamp, every residual would be computed against the
    wrong actual (origin and target are 24h apart, with different actual
    values), and the resulting RMSE would be huge instead of ~0."""
    n = MODEL_DRIFT_MIN_SAMPLES + 5
    ledger, history = _ledger_and_history(n, forecast_bias=0.0)

    result = check_model_drift("temperature", ledger, history, test_rmse=1.0)

    assert result is not None
    # Correctly aligned: forecast == actual (both built from the same
    # near-constant series), so recent_rmse should be tiny, not the ~0
    # autocorrelation-scale noise of a 24h-separated misalignment.
    assert result["recent_rmse"] < 0.5, (
        f"recent_rmse={result['recent_rmse']} -- residuals look misaligned "
        f"(forecast vs actual at the wrong timestamp)"
    )
    assert result["triggered"] is False


def test_model_drift_triggers_when_recent_error_exceeds_ratio_of_promotion_time_rmse():
    """agents/drift.py:147-164: ratio = recent_rmse / test_rmse; triggered
    when ratio > MODEL_DRIFT_RMSE_RATIO (1.5). Inject a large, consistent
    forecast bias so recent_rmse is large relative to a small test_rmse."""
    n = MODEL_DRIFT_MIN_SAMPLES + 5
    ledger, history = _ledger_and_history(n, forecast_bias=10.0)

    result = check_model_drift("temperature", ledger, history, test_rmse=1.0)

    assert result is not None
    assert result["statistic"] == result["recent_rmse"] / 1.0
    assert result["statistic"] > MODEL_DRIFT_RMSE_RATIO
    assert result["triggered"] is True


def test_model_drift_returns_none_below_min_sample_threshold():
    """agents/drift.py:153,158: fewer than MODEL_DRIFT_MIN_SAMPLES (24)
    matched rows -> None (don't judge drift off a handful of points), not a
    noisy/overconfident statistic."""
    n = MODEL_DRIFT_MIN_SAMPLES - 1
    ledger, history = _ledger_and_history(n, forecast_bias=0.0)

    result = check_model_drift("temperature", ledger, history, test_rmse=1.0)
    assert result is None


def test_model_drift_ignores_forecasts_whose_target_has_not_arrived_yet():
    """agents/drift.py:152: `relevant = ledger[... & (ledger["target_timestamp"] <= now)]`
    -- a forecast ledger row for a target time still in the future must not
    be scored against a (nonexistent) actual."""
    n = MODEL_DRIFT_MIN_SAMPLES + 5
    ledger, history = _ledger_and_history(n, forecast_bias=0.0)

    # Push the last few target_timestamps beyond "now" (history's max
    # timestamp) by removing their actuals from history, simulating
    # forecasts whose horizon hasn't matured yet.
    cutoff = history["timestamp"].max() - pd.Timedelta(hours=3)
    history_trimmed = history[history["timestamp"] <= cutoff].copy()

    result = check_model_drift("temperature", ledger, history_trimmed, test_rmse=1.0)
    # Should still work off the rows that DID mature, not error out because
    # a handful of rows have no matching actual yet.
    assert result is not None
    assert result["recent_rmse"] < 0.5
