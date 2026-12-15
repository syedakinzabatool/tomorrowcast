"""Unit tests for agents/config.py's ALERT_THRESHOLDS/COLD_THRESHOLDS and
agents/alert.py's rule evaluator (classify_metric).

Covers:
- UT-016: AQI rule boundaries, at threshold-1/threshold/threshold+1 for
  every configured US EPA AQI cutoff.
- UT-020: Alert rule evaluation more broadly -- safe, boundary, and
  hazardous values across every configured metric (temperature's hot AND
  cold sides, precipitation, humidity, uv_index, wind), confirming the
  documented inclusive (">=" / "<=") boundary and "highest crossed level
  wins" behavior.
"""
from __future__ import annotations

import pytest

from agents.config import ALERT_THRESHOLDS, COLD_THRESHOLDS, classify_metric

# ---------------------------------------------------------------------------
# UT-016: AQI rule boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (99, None),
        (100, "unhealthy_sensitive"),
        (101, "unhealthy_sensitive"),
        (149, "unhealthy_sensitive"),
        (150, "unhealthy"),
        (151, "unhealthy"),
        (299, "unhealthy"),
        (300, "hazardous"),
        (301, "hazardous"),
    ],
)
def test_aqi_threshold_boundaries_are_inclusive_on_the_low_side(value, expected):
    """classify_metric uses `value >= cutoff`, so the cutoff value itself
    already belongs to the higher band (inclusive on crossing)."""
    assert classify_metric("aqi", value) == expected


def test_aqi_thresholds_are_exactly_the_three_configured_in_agents_config():
    assert [c for _, c in ALERT_THRESHOLDS["aqi"]] == [100, 150, 300]


# ---------------------------------------------------------------------------
# UT-020: Alert rule evaluation -- safe / boundary / hazardous, every metric
# ---------------------------------------------------------------------------


def test_safe_values_trigger_no_alert_for_every_configured_metric():
    for metric, levels in ALERT_THRESHOLDS.items():
        lowest_cutoff = levels[0][1]
        assert classify_metric(metric, lowest_cutoff - 1) is None


@pytest.mark.parametrize(
    "metric, value, expected",
    [
        ("temperature", 39.9, None),
        ("temperature", 40, "hot"),
        ("temperature", 44.9, "hot"),
        ("temperature", 45, "extreme_heat"),
        ("temperature", 50, "extreme_heat"),
        ("precipitation", 9.9, None),
        ("precipitation", 10, "heavy"),
        ("precipitation", 24.9, "heavy"),
        ("precipitation", 25, "extreme"),
        ("humidity", 84.9, None),
        ("humidity", 85, "high"),
        ("humidity", 100, "high"),
        ("uv_index", 7.9, None),
        ("uv_index", 8, "high"),
        ("uv_index", 10.9, "high"),
        ("uv_index", 11, "extreme"),
        ("wind", 49.9, None),
        ("wind", 50, "strong"),
        ("wind", 74.9, "strong"),
        ("wind", 75, "storm"),
    ],
)
def test_hot_side_boundaries_across_every_metric(metric, value, expected):
    assert classify_metric(metric, value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (5.1, None),
        (5, "cold"),
        (0.1, "cold"),
        (0, "extreme_cold"),
        (-10, "extreme_cold"),
    ],
)
def test_temperature_cold_side_boundaries_are_inclusive_on_the_low_side(value, expected):
    """COLD_THRESHOLDS uses `value <= cutoff` -- the opposite direction
    from the hot-side tables, still inclusive at the exact cutoff."""
    assert classify_metric("temperature", value) == expected


def test_temperature_mild_value_triggers_neither_hot_nor_cold_rule():
    assert classify_metric("temperature", 22.0) is None


def test_cold_thresholds_configured_highest_severity_wins():
    # -10 is colder than both cutoffs (5 and 0); extreme_cold must win,
    # not get overwritten back to "cold" by iteration order.
    assert COLD_THRESHOLDS["temperature"][0] == ("cold", 5)
    assert COLD_THRESHOLDS["temperature"][1] == ("extreme_cold", 0)
    assert classify_metric("temperature", -10) == "extreme_cold"


def test_unconfigured_metric_never_crashes_and_returns_none():
    assert classify_metric("not_a_real_metric", 999) is None
