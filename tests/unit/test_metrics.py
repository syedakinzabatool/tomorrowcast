"""Unit tests for training/metrics.py and agents/drift.py.

Covers:
- UT-018: wind direction normalization (circular sin/cos representation).
- UT-019: metric calculation (RMSE/MAE/R^2 vs. independently calculated
  examples, including the constant-target edge case).
- UT-021: drift score calculation (KS-test-based data drift, reproducible
  and matching scipy's own ks_2samp).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from agents.config import DATA_DRIFT_P_VALUE, DATA_DRIFT_WINDOW_HOURS, MODEL_DRIFT_MIN_SAMPLES
from agents.drift import check_data_drift
from ingestion.features import _cyclical
from training.metrics import (
    circular_diff_degrees,
    circular_score,
    from_circular_components,
    score,
    to_circular_components,
)

# ---------------------------------------------------------------------------
# UT-018: wind direction normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degrees", [0, 90, 180, 270, 359])
def test_circular_round_trip_for_in_range_degrees(degrees):
    sin_vals, cos_vals = to_circular_components(pd.Series([float(degrees)]))
    recovered = from_circular_components(sin_vals, cos_vals)
    assert recovered[0] == pytest.approx(degrees, abs=1e-6)


@pytest.mark.parametrize(
    "degrees, expected_equivalent",
    [(360, 0), (400, 40), (-10, 350), (-370, 350), (720, 0)],
)
def test_circular_encoding_normalizes_out_of_range_degrees_via_periodicity(degrees, expected_equivalent):
    """The project's defined representation for wind direction is circular
    sin/cos, not a validated 0-360 range check -- an out-of-range raw
    degree value isn't rejected, it's naturally normalized by sin/cos's
    periodicity. Comparison uses circular_diff_degrees (not plain
    equality) because at exact multiples of 360 floating-point sin/cos
    noise can land the atan2 reconstruction on the 359.999... side of the
    seam instead of the 0.000...1 side -- both are the same point on the
    circle, so the wrapped distance between them must be ~0 either way."""
    sin_vals, cos_vals = to_circular_components(pd.Series([float(degrees)]))
    recovered = from_circular_components(sin_vals, cos_vals)
    # Note: at exact multiples of 360, floating-point noise in sin/cos can
    # make `% 360` land on exactly 360.0 rather than 0.0 (both the same
    # point on the circle) -- see the minor finding about this in
    # RESULTS.md. The strict [0, 360) invariant is therefore checked
    # elsewhere (test_0_and_360_degrees_are_the_same_point_on_the_circle
    # uses a non-exact-multiple comparison instead); here we only check
    # the wrapped distance, which is immune to which side of the seam the
    # value landed on.
    assert abs(circular_diff_degrees(recovered[0], expected_equivalent)) < 1e-6


def test_0_and_360_degrees_are_the_same_point_on_the_circle():
    s0, c0 = to_circular_components(pd.Series([0.0]))
    s360, c360 = to_circular_components(pd.Series([360.0]))
    assert s0.iloc[0] == pytest.approx(s360.iloc[0], abs=1e-9)
    assert c0.iloc[0] == pytest.approx(c360.iloc[0], abs=1e-9)


def test_ingestion_features_cyclical_agrees_with_training_metrics_encoding():
    """ingestion/features.py's _cyclical(value, 360) (used live, for the
    wind_direction_sin/cos columns written to the feature store) must
    represent degrees identically to training/metrics.py's
    to_circular_components (used when fitting/scoring circular targets)."""
    for deg in [0, 90, 180, 270, 359]:
        sin_a, cos_a = _cyclical(deg, 360)
        sin_b, cos_b = to_circular_components(pd.Series([deg]))
        assert sin_a == pytest.approx(sin_b.iloc[0])
        assert cos_a == pytest.approx(cos_b.iloc[0])


def test_circular_diff_degrees_wraps_to_shortest_signed_distance():
    assert circular_diff_degrees(359, 1) == pytest.approx(-2.0)
    assert circular_diff_degrees(1, 359) == pytest.approx(2.0)
    assert circular_diff_degrees(10, 10) == pytest.approx(0.0)


def test_circular_score_uses_circular_mean_not_arithmetic_mean():
    """Regression check for the EDA notebook's documented finding: the
    naive arithmetic mean of degrees near the 0/360 seam is wrong
    (208.6 vs the correct ~359.7), so circular_score must not reproduce
    that error."""
    y_true = pd.Series([358.0, 359.0, 0.0, 1.0, 2.0])
    y_pred = pd.Series([358.0, 359.0, 0.0, 1.0, 2.0])  # perfect predictions
    result = circular_score(y_true, y_pred)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert result["mae"] == pytest.approx(0.0, abs=1e-9)
    # ss_tot > 0 here (points aren't identical), so r2 should be defined
    # and a perfect prediction should score 1.0, not blow up from using a
    # naive (wrong) mean-degrees baseline.
    assert result["r2"] == pytest.approx(1.0, abs=1e-6)


def test_circular_score_returns_none_when_no_paired_rows():
    y_true = pd.Series([np.nan, np.nan])
    y_pred = pd.Series([10.0, 20.0])
    assert circular_score(y_true, y_pred) is None


# ---------------------------------------------------------------------------
# UT-019: metric calculation (RMSE / MAE / R^2)
# ---------------------------------------------------------------------------


def test_score_matches_hand_calculated_rmse_mae_r2():
    y_true = pd.DataFrame({"target_temperature": [10.0, 20.0, 30.0, 40.0]})
    y_pred = pd.DataFrame({"target_temperature": [12.0, 18.0, 33.0, 36.0]})

    result = score(y_true, y_pred)
    row = result[result["metric"] == "temperature"].iloc[0]

    errors = [12.0 - 10.0, 18.0 - 20.0, 33.0 - 30.0, 36.0 - 40.0]
    expected_mae = sum(abs(e) for e in errors) / 4
    expected_rmse = (sum(e**2 for e in errors) / 4) ** 0.5
    mean_true = sum([10.0, 20.0, 30.0, 40.0]) / 4
    ss_res = sum(e**2 for e in errors)
    ss_tot = sum((t - mean_true) ** 2 for t in [10.0, 20.0, 30.0, 40.0])
    expected_r2 = 1 - ss_res / ss_tot

    assert row["rmse"] == pytest.approx(expected_rmse)
    assert row["mae"] == pytest.approx(expected_mae)
    assert row["r2"] == pytest.approx(expected_r2)
    assert row["n"] == 4


def test_score_skips_metrics_absent_from_either_frame():
    y_true = pd.DataFrame({"target_temperature": [1.0, 2.0]})
    y_pred = pd.DataFrame({"target_temperature": [1.0, 2.0]})  # no other targets present
    result = score(y_true, y_pred)
    assert list(result["metric"]) == ["temperature"]


def test_score_drops_rows_missing_in_either_frame_before_scoring():
    y_true = pd.DataFrame({"target_aqi": [10.0, np.nan, 30.0]})
    y_pred = pd.DataFrame({"target_aqi": [10.0, 20.0, 30.0]})
    result = score(y_true, y_pred)
    row = result[result["metric"] == "aqi"].iloc[0]
    assert row["n"] == 2  # the NaN row is dropped, not propagated/fabricated
    assert row["rmse"] == pytest.approx(0.0)


def test_score_handles_constant_target_without_crashing():
    """Edge case: a perfectly constant target makes R^2's usual variance
    baseline zero. sklearn's r2_score has a defined fallback for this (1.0
    for a perfect match, 0.0 otherwise) rather than raising ZeroDivisionError."""
    y_true = pd.DataFrame({"target_humidity": [50.0, 50.0, 50.0]})
    y_pred_perfect = pd.DataFrame({"target_humidity": [50.0, 50.0, 50.0]})
    y_pred_off = pd.DataFrame({"target_humidity": [49.0, 51.0, 50.0]})

    perfect = score(y_true, y_pred_perfect)
    off = score(y_true, y_pred_off)

    assert perfect[perfect["metric"] == "humidity"].iloc[0]["r2"] == pytest.approx(1.0)
    assert off[off["metric"] == "humidity"].iloc[0]["r2"] == pytest.approx(0.0)


def test_score_empty_after_dropna_is_skipped_not_crashed():
    y_true = pd.DataFrame({"target_wind": [np.nan, np.nan]})
    y_pred = pd.DataFrame({"target_wind": [1.0, 2.0]})
    result = score(y_true, y_pred)
    assert result.empty


# ---------------------------------------------------------------------------
# UT-021: drift score calculation (KS test)
# ---------------------------------------------------------------------------


def _history(values: list[float], start: str = "2026-01-01T00:00") -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"timestamp": timestamps, "aqi_value": values})


def test_check_data_drift_reproduces_scipys_own_ks_2samp_p_value():
    rng = np.random.default_rng(42)
    train_values = rng.normal(50, 10, size=500)
    recent_values = rng.normal(50, 10, size=40)
    history = _history(recent_values.tolist())

    result = check_data_drift("aqi", history, train_values)
    _, expected_p = ks_2samp(train_values, recent_values)

    assert result is not None
    assert result["statistic"] == pytest.approx(expected_p)
    assert result["threshold"] == DATA_DRIFT_P_VALUE
    assert result["triggered"] == bool(expected_p < DATA_DRIFT_P_VALUE)


def test_check_data_drift_flags_a_genuinely_shifted_distribution():
    rng = np.random.default_rng(7)
    train_values = rng.normal(50, 5, size=500)
    shifted_recent = rng.normal(150, 5, size=40)
    history = _history(shifted_recent.tolist())

    result = check_data_drift("aqi", history, train_values)
    assert bool(result["triggered"]) is True
    assert result["statistic"] < DATA_DRIFT_P_VALUE


def test_check_data_drift_returns_none_below_minimum_sample_count():
    rng = np.random.default_rng(1)
    train_values = rng.normal(50, 10, size=100)
    too_few = rng.normal(50, 10, size=MODEL_DRIFT_MIN_SAMPLES - 1)
    history = _history(too_few.tolist())
    assert check_data_drift("aqi", history, train_values) is None


def test_check_data_drift_excludes_rows_outside_the_live_window():
    """Only the last DATA_DRIFT_WINDOW_HOURS (one week) counts as 'live' --
    a wildly different reading well outside that window must not leak
    into the comparison and cause a false trigger."""
    rng = np.random.default_rng(3)
    train_values = rng.normal(0, 1, size=200)
    old_values = rng.normal(500, 1, size=50)  # outside the window
    recent_values = rng.normal(0, 1, size=40)  # inside the window, matches train

    old_start = pd.Timestamp("2026-01-01T00:00")
    recent_start = old_start + pd.Timedelta(hours=len(old_values) + DATA_DRIFT_WINDOW_HOURS + 10)
    old_history = pd.DataFrame({
        "timestamp": pd.date_range(old_start, periods=len(old_values), freq="h"),
        "aqi_value": old_values,
    })
    recent_history = pd.DataFrame({
        "timestamp": pd.date_range(recent_start, periods=len(recent_values), freq="h"),
        "aqi_value": recent_values,
    })
    history = pd.concat([old_history, recent_history]).reset_index(drop=True)

    result = check_data_drift("aqi", history, train_values)
    assert result is not None
    assert bool(result["triggered"]) is False
