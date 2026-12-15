"""Unit tests for ingestion/backfill.py's target-alignment logic.

Covers UT-013: 24-hour target alignment -- each feature row's
target_<metric> must map to the observation exactly 24h later, not merely
the next row in the table.
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from common.config import METRICS
from ingestion.backfill import TARGET_HORIZON_HOURS, build_targets, build_targets_from_features

RAW_FIELDS = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "uv_index", "aqi"]


def _fused_fixture(n_hours: int, start: str = "2026-01-01T00:00") -> pd.DataFrame:
    """Exact, gap-free hourly timestamps. Every raw field's value equals
    its row's integer position, so "the value 24 positions ahead" and
    "the value 24 hours ahead" are trivially distinguishable from any
    other offset."""
    timestamps = pd.date_range(start, periods=n_hours, freq="h")
    df = pd.DataFrame({"timestamp": timestamps})
    for field in RAW_FIELDS:
        df[field] = list(range(n_hours))
    return df


def test_build_targets_maps_to_value_exactly_24h_later_not_next_row():
    fused = _fused_fixture(30)
    targets = build_targets(fused)

    # Sanity: row 24 really is 24 hours after row 0 in this fixture.
    assert fused["timestamp"].iloc[24] - fused["timestamp"].iloc[0] == pd.Timedelta(hours=TARGET_HORIZON_HOURS)

    for metric in METRICS:
        assert targets[f"target_{metric}"].iloc[0] == pytest.approx(24.0)
        assert targets[f"target_{metric}"].iloc[1] == pytest.approx(25.0)
    assert targets["target_wind_direction"].iloc[0] == pytest.approx(24.0)


def test_build_targets_available_flag_marks_unmatured_rows_not_drop_them():
    n = 30
    fused = _fused_fixture(n)
    targets = build_targets(fused)

    assert len(targets) == n  # flagged, never dropped
    # Rows whose +24h timestamp still falls within the fixture are available.
    assert bool(targets["target_available"].iloc[0]) is True
    assert bool(targets["target_available"].iloc[n - TARGET_HORIZON_HOURS - 1]) is True
    # Rows in the last 24h window have no future observation yet.
    assert bool(targets["target_available"].iloc[n - TARGET_HORIZON_HOURS]) is False
    assert bool(targets["target_available"].iloc[-1]) is False
    assert math.isnan(targets["target_temperature"].iloc[-1])


def test_build_targets_from_features_reconstructs_wind_direction_losslessly():
    """build_targets_from_features reconstructs wind_direction from its
    sin/cos encoding via atan2 before shifting by TARGET_HORIZON_HOURS --
    must round-trip exactly for values across the 0/360 seam. The special
    test degrees are placed at rows [24..30] so that, after the -24h
    shift, row i's target (i in 0..6) is exactly the special value at
    row 24+i."""
    n = 31
    special_degrees = [0.0, 1.0, 90.0, 179.0, 180.0, 270.0, 359.0]
    degrees = [10.0] * (n - len(special_degrees)) + special_degrees
    timestamps = pd.date_range("2026-01-01T00:00", periods=n, freq="h")
    history = pd.DataFrame({"timestamp": timestamps})
    for metric in METRICS:
        history[f"{metric}_value"] = list(range(n))
    radians = [math.radians(d) for d in degrees]
    history["wind_direction_sin"] = [math.sin(r) for r in radians]
    history["wind_direction_cos"] = [math.cos(r) for r in radians]

    targets = build_targets_from_features(history)

    for i, expected_deg in enumerate(special_degrees):
        assert targets["target_wind_direction"].iloc[i] == pytest.approx(expected_deg, abs=1e-6)


def test_build_targets_handles_a_gap_by_timestamp_not_row_position():
    """Regression test for the fixed bug: build_targets() used to shift by
    TARGET_HORIZON_HOURS *rows*, not by matching each row's timestamp to
    one exactly 24h later -- a gap in the input (a real possibility for
    live-ingested data) silently mislabeled a wrong-hour value as the
    24h-ahead target. Fixed via _target_at_horizon(), a timestamp-indexed
    lookup; this test checks every row against the ORIGINAL, ungapped data
    as ground truth, and expects NaN (not a wrong value) wherever the gap
    actually removed the one row a target lookup needed."""
    fused = _fused_fixture(30)
    # Drop one row (position 10) to create a gap, same way a single missed
    # ingestion run would.
    gapped = pd.concat([fused.iloc[:10], fused.iloc[11:]]).reset_index(drop=True)

    targets = build_targets(gapped)
    truth = fused.set_index("timestamp")["temperature"]

    for i, row_ts in enumerate(gapped["timestamp"]):
        target_ts = row_ts + pd.Timedelta(hours=TARGET_HORIZON_HOURS)
        actual = targets["target_temperature"].iloc[i]
        if target_ts in truth.index:
            assert actual == pytest.approx(truth[target_ts]), (
                f"row {i} ({row_ts}): expected the real value at {target_ts}, got {actual}"
            )
        else:
            assert math.isnan(actual), f"row {i} ({row_ts}): no row exists at {target_ts}, expected NaN, got {actual}"
