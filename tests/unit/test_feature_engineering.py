"""Unit tests for ingestion/features.py -- engineer_features().

Covers:
- UT-009: hour feature generation (cyclical hour_sin/hour_cos).
- UT-010: calendar feature generation around month/weekday boundaries
  (dow_sin/dow_cos, month_sin/month_cos).
- UT-011: rolling average calculation (metric_roll_3h / metric_roll_24h).
- UT-012: rate-of-change calculation (metric_roc_1h).
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from ingestion.features import _cyclical, engineer_features


def _new_row(timestamp, **overrides):
    base = {
        "timestamp": timestamp,
        "temperature": 25.0,
        "humidity": 40,
        "precipitation": 0.0,
        "wind_speed": 10.0,
        "wind_direction": 180,
        "uv_index": 3.0,
        "aqi": 70,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# UT-009: hour feature generation
# ---------------------------------------------------------------------------


def test_hour_feature_matches_the_timestamps_own_hour():
    """Architecture note: the pipeline keeps every timestamp in UTC end to
    end (ingestion/sources.py's module docstring) -- there is no local
    Asia/Karachi conversion anywhere before feature engineering, so "the
    intended timezone" for this feature is UTC. See RESULTS.md UT-007 for
    why no separate local-display conversion exists to test."""
    features = engineer_features(pd.DataFrame(), _new_row("2026-06-15T14:00"))
    expected_sin, expected_cos = _cyclical(14, 24)
    assert features["hour_sin"] == pytest.approx(expected_sin)
    assert features["hour_cos"] == pytest.approx(expected_cos)


def test_hour_0_and_hour_12_are_diametrically_opposite():
    f0 = engineer_features(pd.DataFrame(), _new_row("2026-06-15T00:00"))
    f12 = engineer_features(pd.DataFrame(), _new_row("2026-06-15T12:00"))
    assert f0["hour_sin"] == pytest.approx(-f12["hour_sin"], abs=1e-9)
    assert f0["hour_cos"] == pytest.approx(-f12["hour_cos"], abs=1e-9)


def test_hour_23_and_following_hour_0_are_cycle_neighbors_not_a_cliff():
    f23 = engineer_features(pd.DataFrame(), _new_row("2026-06-15T23:00"))
    f0_next_day = engineer_features(pd.DataFrame(), _new_row("2026-06-16T00:00"))
    dist = math.hypot(f23["hour_sin"] - f0_next_day["hour_sin"], f23["hour_cos"] - f0_next_day["hour_cos"])
    expected_adjacent_chord = 2 * math.sin(math.pi / 24)
    assert dist == pytest.approx(expected_adjacent_chord, abs=1e-9)


# ---------------------------------------------------------------------------
# UT-010: calendar feature generation around month/year and weekday boundaries
# ---------------------------------------------------------------------------


def test_month_feature_wraps_from_december_to_january():
    f_dec31 = engineer_features(pd.DataFrame(), _new_row("2026-12-31T10:00"))
    f_jan1 = engineer_features(pd.DataFrame(), _new_row("2027-01-01T10:00"))
    dist = math.hypot(f_dec31["month_sin"] - f_jan1["month_sin"], f_dec31["month_cos"] - f_jan1["month_cos"])
    expected_adjacent_chord = 2 * math.sin(math.pi / 12)
    assert dist == pytest.approx(expected_adjacent_chord, abs=1e-9)


def test_dow_feature_wraps_from_sunday_to_monday():
    # Confirmed via pandas: 2026-12-13 is a Sunday (dayofweek=6),
    # 2026-12-14 is the following Monday (dayofweek=0).
    assert pd.Timestamp("2026-12-13").dayofweek == 6
    assert pd.Timestamp("2026-12-14").dayofweek == 0

    f_sun = engineer_features(pd.DataFrame(), _new_row("2026-12-13T10:00"))
    f_mon = engineer_features(pd.DataFrame(), _new_row("2026-12-14T10:00"))
    dist = math.hypot(f_sun["dow_sin"] - f_mon["dow_sin"], f_sun["dow_cos"] - f_mon["dow_cos"])
    expected_adjacent_chord = 2 * math.sin(math.pi / 7)
    assert dist == pytest.approx(expected_adjacent_chord, abs=1e-9)


def test_dow_and_month_features_match_direct_cyclical_calculation():
    row = _new_row("2026-03-10T08:00")  # Tuesday, March
    ts = pd.Timestamp("2026-03-10T08:00")
    features = engineer_features(pd.DataFrame(), row)
    exp_dow_sin, exp_dow_cos = _cyclical(ts.dayofweek, 7)
    exp_month_sin, exp_month_cos = _cyclical(ts.month - 1, 12)
    assert features["dow_sin"] == pytest.approx(exp_dow_sin)
    assert features["dow_cos"] == pytest.approx(exp_dow_cos)
    assert features["month_sin"] == pytest.approx(exp_month_sin)
    assert features["month_cos"] == pytest.approx(exp_month_cos)


# ---------------------------------------------------------------------------
# UT-011: rolling average calculation
# ---------------------------------------------------------------------------


def _history_with(field: str, values: list[float]) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01T00:00", periods=len(values), freq="h")
    return pd.DataFrame({"timestamp": timestamps, field: values})


def test_rolling_average_known_sequence_full_window():
    """temperature history [10, 20, 30], new value 40 -> roll_3h should be
    mean(20, 30, 40) = 30.0 (last 2 history points + current), roll_24h
    should be mean(10, 20, 30, 40) = 25.0 (fewer than 24 points available,
    so it averages over everything there is -- documented behavior, not a
    failure)."""
    history = _history_with("temperature", [10.0, 20.0, 30.0])
    features = engineer_features(history, _new_row("2026-01-01T03:00", temperature=40.0))
    assert features["temperature_roll_3h"] == pytest.approx(30.0)
    assert features["temperature_roll_24h"] == pytest.approx(25.0)


def test_rolling_average_insufficient_history_averages_over_whats_available():
    """UT-011's 'insufficient history handled as documented' case: only 1
    historical point exists for a 3h window -- the function must not raise
    or demand 3 real points, it averages over what it has (1 history point
    + current = 2 points)."""
    history = _history_with("temperature", [10.0])
    features = engineer_features(history, _new_row("2026-01-01T01:00", temperature=40.0))
    assert features["temperature_roll_3h"] == pytest.approx((10.0 + 40.0) / 2)


def test_rolling_average_no_history_at_all_is_nan_not_zero():
    """Brand-new metric / very first row ever: no history frame at all (or
    the metric's column missing from it) -> NaN, not a fabricated 0."""
    features = engineer_features(pd.DataFrame(), _new_row("2026-01-01T00:00", temperature=40.0))
    assert math.isnan(features["temperature_roll_3h"])
    assert math.isnan(features["temperature_roll_24h"])


def test_rolling_average_missing_history_value_is_dropped_not_poisoning():
    """Regression test for the fixed bug: engineer_features() used to drop
    missing values from the rolling window via `v is not None`, but a
    missing float read back from a real Hopsworks feature group is NaN,
    not None -- `NaN is not None` is True, so that filter never actually
    removed it, and one missing hour anywhere in the lookback window
    silently turned the whole `_roll_Nh` average to NaN. Fixed with
    pd.notna(); this now averages over the remaining valid points instead."""
    history = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01T00:00", periods=2, freq="h"),
        "temperature": [10.0, None],  # pandas stores this as [10.0, NaN], not [10.0, None]
    })
    assert history["temperature"].iloc[1] is not None  # it's NaN, confirming the premise

    features = engineer_features(history, _new_row("2026-01-01T02:00", temperature=30.0))

    # mean(10.0, 30.0) = 20.0, with the NaN hour correctly dropped.
    assert features["temperature_roll_3h"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# UT-012: rate-of-change calculation
# ---------------------------------------------------------------------------


def test_rate_of_change_known_sequence():
    history = _history_with("temperature", [10.0, 20.0, 30.0])
    features = engineer_features(history, _new_row("2026-01-01T03:00", temperature=40.0))
    assert features["temperature_roc_1h"] == pytest.approx(40.0 - 30.0)


def test_rate_of_change_negative_difference():
    history = _history_with("temperature", [30.0])
    features = engineer_features(history, _new_row("2026-01-01T01:00", temperature=18.0))
    assert features["temperature_roc_1h"] == pytest.approx(-12.0)


def test_rate_of_change_is_nan_when_current_value_missing():
    """Safe-on-missing-input behavior: a missing current reading must
    produce NaN, not a crash and not a fabricated 0 change."""
    history = _history_with("temperature", [30.0])
    features = engineer_features(history, _new_row("2026-01-01T01:00", temperature=None))
    assert math.isnan(features["temperature_roc_1h"])
    assert math.isnan(features["temperature_value"])


def test_rate_of_change_is_nan_with_no_prior_history():
    features = engineer_features(pd.DataFrame(), _new_row("2026-01-01T00:00", temperature=20.0))
    assert math.isnan(features["temperature_roc_1h"])
