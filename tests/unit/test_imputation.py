"""Unit tests for ingestion/fuse.py and ingestion/run_ingestion.py.

Covers:
- UT-003: missing-value imputation (short-gap forward-fill, per fuse.py's
  documented priority rule).
- UT-004: all-sources-missing handling (never fabricate a value).
- UT-005: duplicate timestamp handling (run_ingestion.run()'s
  already-fully-ingested skip check).
- UT-008: source alignment between the weather and air-quality
  observations being fused.
"""
from __future__ import annotations

import pandas as pd
import pytest

from ingestion.fuse import FUSED_FIELDS, MAX_FORWARD_FILL_HOURS, fuse_observation
from ingestion import run_ingestion


def _weather(**overrides):
    base = {
        "timestamp": "2026-01-01T10:00",
        "temperature": 20.0,
        "humidity": 50,
        "precipitation": 0.0,
        "wind_speed": 5.0,
        "wind_direction": 100,
        "uv_index": 1.0,
    }
    base.update(overrides)
    return base


def _air_quality(**overrides):
    base = {"timestamp": "2026-01-01T10:00", "aqi": 80}
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# UT-003: missing-value imputation
# ---------------------------------------------------------------------------


def test_fuse_observation_prefers_primary_source_when_present():
    fused = fuse_observation(_weather(), _air_quality(), openweather=None, last_row=None, hours_since_last=None)
    assert fused["temperature"] == 20.0
    assert fused["temperature_source"] == "open-meteo"
    assert fused["temperature_imputed"] is False
    assert fused["aqi"] == 80


def test_fuse_observation_short_gap_forward_filled_and_flagged():
    """Documented rule: a gap no older than MAX_FORWARD_FILL_HOURS forward-
    fills the last known value, explicitly flagged imputed=True (never
    blended in invisibly)."""
    last_row = {"temperature": 19.5}
    fused = fuse_observation(
        _weather(temperature=None), _air_quality(), openweather=None,
        last_row=last_row, hours_since_last=MAX_FORWARD_FILL_HOURS,
    )
    assert fused["temperature"] == 19.5
    assert fused["temperature_source"] == "forward-fill"
    assert fused["temperature_imputed"] is True


def test_fuse_observation_falls_back_to_openweather_before_forward_fill():
    """Secondary source outranks forward-fill in the documented priority
    order (primary -> secondary -> bounded forward-fill -> none)."""
    openweather = {"temperature": 22.0, "humidity": 48, "wind_speed": 6.0, "wind_direction": 110}
    last_row = {"temperature": 19.5}
    fused = fuse_observation(
        _weather(temperature=None), _air_quality(), openweather,
        last_row=last_row, hours_since_last=1,
    )
    assert fused["temperature"] == 22.0
    assert fused["temperature_source"] == "openweather"
    assert fused["temperature_imputed"] is False


def test_fuse_observation_gap_beyond_window_not_forward_filled():
    """A gap OLDER than MAX_FORWARD_FILL_HOURS must not be forward-filled
    from a stale value -- it should fall through to None+imputed instead."""
    last_row = {"temperature": 19.5}
    fused = fuse_observation(
        _weather(temperature=None), _air_quality(), openweather=None,
        last_row=last_row, hours_since_last=MAX_FORWARD_FILL_HOURS + 0.01,
    )
    assert fused["temperature"] is None
    assert fused["temperature_source"] == "none"
    assert fused["temperature_imputed"] is True


def test_fuse_observation_openweather_ineligible_fields_skip_straight_through():
    """precipitation/uv_index/aqi aren't in OPENWEATHER_FALLBACK_FIELDS
    (OpenWeather's free endpoint doesn't report them) -- a missing value
    there must not silently pull from openweather at all."""
    openweather = {"temperature": 22.0, "humidity": 48, "wind_speed": 6.0, "wind_direction": 110}
    fused = fuse_observation(
        _weather(precipitation=None, uv_index=None), _air_quality(aqi=None),
        openweather, last_row=None, hours_since_last=None,
    )
    assert fused["precipitation"] is None and fused["precipitation_source"] == "none"
    assert fused["uv_index"] is None and fused["uv_index_source"] == "none"
    assert fused["aqi"] is None and fused["aqi_source"] == "none"


# ---------------------------------------------------------------------------
# UT-004: all-values-missing handling
# ---------------------------------------------------------------------------


def test_fuse_observation_all_sources_missing_never_fabricates_a_value():
    weather = _weather(temperature=None, humidity=None, precipitation=None,
                        wind_speed=None, wind_direction=None, uv_index=None)
    air_quality = _air_quality(aqi=None)
    fused = fuse_observation(weather, air_quality, openweather=None, last_row=None, hours_since_last=None)
    for field in FUSED_FIELDS:
        assert fused[field] is None, f"{field} should stay None, not fabricated"
        assert fused[f"{field}_source"] == "none"
        assert fused[f"{field}_imputed"] is True


def test_fuse_observation_all_missing_with_no_recent_history_still_none():
    """Even with a last_row available, if hours_since_last is None (no
    known gap size) the forward-fill branch must not fire."""
    fused = fuse_observation(
        _weather(temperature=None), _air_quality(), openweather=None,
        last_row={"temperature": 99.0}, hours_since_last=None,
    )
    assert fused["temperature"] is None
    assert fused["temperature_source"] == "none"
    assert fused["temperature_imputed"] is True


# ---------------------------------------------------------------------------
# UT-008: source alignment (weather vs. air-quality timestamps)
# ---------------------------------------------------------------------------


def test_fuse_observation_timestamp_comes_from_weather_source():
    fused = fuse_observation(_weather(), _air_quality(), openweather=None, last_row=None, hours_since_last=None)
    assert fused["timestamp"] == pd.Timestamp("2026-01-01T10:00")


def test_fuse_observation_rejects_a_misaligned_air_quality_timestamp():
    """Regression test for the fixed bug: fuse_observation() used to have
    no tolerance/alignment check between weather's and air_quality's own
    timestamps, so a misaligned air-quality reading (here 3h off from the
    weather observation) was silently merged in and stamped with weather's
    timestamp. Fixed: a mismatched air_quality timestamp is now treated as
    missing for this hour and flows through the normal missing-field
    pipeline (no openweather/last_row here, so it ends up flagged, not
    silently guessed)."""
    weather = _weather()
    misaligned_air_quality = _air_quality(timestamp="2026-01-01T07:00", aqi=999)

    fused = fuse_observation(weather, misaligned_air_quality, openweather=None, last_row=None, hours_since_last=None)

    assert fused["timestamp"] == pd.Timestamp("2026-01-01T10:00")
    assert fused["aqi"] is None  # the mismatched 999 is never used
    assert fused["aqi_source"] == "none"
    assert fused["aqi_imputed"] is True


# ---------------------------------------------------------------------------
# UT-005: duplicate timestamp handling (run_ingestion.run()'s skip check)
# ---------------------------------------------------------------------------


class _FakeFeatureGroup:
    def __init__(self, existing: pd.DataFrame):
        self._existing = existing
        self.inserted: list[pd.DataFrame] = []

    def read(self):
        return self._existing

    def insert(self, df, write_options=None):
        self.inserted.append(df)


def _patch_fetchers(monkeypatch, weather, air_quality):
    monkeypatch.setattr(run_ingestion, "fetch_open_meteo_weather", lambda: weather)
    monkeypatch.setattr(run_ingestion, "fetch_open_meteo_air_quality", lambda: air_quality)
    monkeypatch.setattr(run_ingestion, "fetch_openweather_current", lambda: None)


def test_run_ingestion_skips_when_hour_already_fully_ingested(monkeypatch):
    """Documented dedup rule: run() checks the *features* feature group
    (not the raw one) for an existing row at or after this hour, and skips
    re-ingesting a duplicate observation for the same source+timestamp."""
    weather = _weather()
    air_quality = _air_quality()
    _patch_fetchers(monkeypatch, weather, air_quality)

    raw_fg = _FakeFeatureGroup(pd.DataFrame())
    features_fg = _FakeFeatureGroup(pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-01T10:00")]}))

    def fake_get_or_create(name, **kwargs):
        return {"lahore_raw_observations": raw_fg, "lahore_engineered_features": features_fg}[name]

    monkeypatch.setattr(run_ingestion, "get_or_create_feature_group", fake_get_or_create)

    result = run_ingestion.run()

    assert result["skipped"] is True
    assert raw_fg.inserted == []
    assert features_fg.inserted == []


def test_run_ingestion_proceeds_when_hour_not_yet_ingested(monkeypatch):
    weather = _weather()
    air_quality = _air_quality()
    _patch_fetchers(monkeypatch, weather, air_quality)

    raw_fg = _FakeFeatureGroup(pd.DataFrame())
    features_fg = _FakeFeatureGroup(pd.DataFrame())  # nothing ingested yet

    def fake_get_or_create(name, **kwargs):
        return {"lahore_raw_observations": raw_fg, "lahore_engineered_features": features_fg}[name]

    monkeypatch.setattr(run_ingestion, "get_or_create_feature_group", fake_get_or_create)

    result = run_ingestion.run()

    assert result["skipped"] is False
    assert len(raw_fg.inserted) == 1
    assert len(features_fg.inserted) == 1
