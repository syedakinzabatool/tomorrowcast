"""Unit tests for ingestion/sources.py.

Covers:
- UT-001: API JSON parsing (OpenWeather secondary-source response parser,
  fetch_openweather_current -- this project has no separate AQICN
  integration, so this is the only "external weather API JSON parser" that
  exists to test; see test_imputation.py / RESULTS.md for why UT-002
  (AQICN) is NOT APPLICABLE).
- UT-006: timestamp parsing (_latest_complete_hour_index, the pure helper
  that picks the latest non-future hourly timestamp out of Open-Meteo's
  response).

All network calls are mocked via unittest.mock -- no real HTTP requests.
"""
from __future__ import annotations

import datetime as dt

import pytest
import requests

from ingestion import sources


class _FakeResponse:
    """Minimal stand-in for requests.Response -- only .json() is used by
    the functions under test."""

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


# ---------------------------------------------------------------------------
# UT-001: API JSON parsing -- OpenWeather (secondary source) response parser
# ---------------------------------------------------------------------------


def test_fetch_openweather_current_parses_valid_response(monkeypatch):
    """A valid OpenWeather /data/2.5/weather fixture should be parsed into
    the fused-field shape fuse.py expects, with correct values and types."""
    fixture = {
        "main": {"temp": 21.4, "humidity": 55},
        "wind": {"speed": 3.6, "deg": 180},
    }
    monkeypatch.setattr(sources, "optional_env", lambda name: "fake-key")
    monkeypatch.setattr(sources, "_get_with_retries", lambda url, params: _FakeResponse(fixture))

    result = sources.fetch_openweather_current()

    assert result is not None
    assert result["temperature"] == pytest.approx(21.4)
    assert isinstance(result["temperature"], float)
    assert result["humidity"] == 55
    assert isinstance(result["humidity"], int)
    # Documented unit conversion: OpenWeather reports wind speed in m/s,
    # fuse.py expects km/h to match Open-Meteo's configured unit.
    assert result["wind_speed"] == pytest.approx(3.6 * 3.6)
    assert result["wind_direction"] == 180


def test_fetch_openweather_current_missing_wind_deg_is_none_not_fabricated():
    """OpenWeather omits "deg" entirely for calm wind. The parser must
    surface that as None, not invent a direction."""
    fixture = {"main": {"temp": 10.0, "humidity": 40}, "wind": {"speed": 1.0}}

    def fake_get(url, params):
        return _FakeResponse(fixture)

    orig_env, orig_get = sources.optional_env, sources._get_with_retries
    sources.optional_env = lambda name: "fake-key"
    sources._get_with_retries = fake_get
    try:
        result = sources.fetch_openweather_current()
    finally:
        sources.optional_env, sources._get_with_retries = orig_env, orig_get

    assert result["wind_direction"] is None


def test_fetch_openweather_current_without_api_key_returns_none(monkeypatch):
    """No OPENWEATHER_API_KEY configured -> secondary source is simply
    unavailable, never an exception (brief: never take down the run)."""
    monkeypatch.setattr(sources, "optional_env", lambda name: None)
    assert sources.fetch_openweather_current() is None


def test_fetch_openweather_current_request_failure_returns_none(monkeypatch):
    """Provider errors / network failures must not be treated as valid
    observations -- same rule the architecture notes call for AQICN-style
    provider errors in general."""
    monkeypatch.setattr(sources, "optional_env", lambda name: "fake-key")

    def raise_it(url, params):
        raise requests.RequestException("connection reset")

    monkeypatch.setattr(sources, "_get_with_retries", raise_it)
    assert sources.fetch_openweather_current() is None


# ---------------------------------------------------------------------------
# UT-006: timestamp parsing -- _latest_complete_hour_index
# ---------------------------------------------------------------------------


def test_latest_complete_hour_index_picks_last_non_future_timestamp():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    timestamps = [
        (now - dt.timedelta(hours=2)).isoformat(),
        (now - dt.timedelta(hours=1)).isoformat(),
        (now - dt.timedelta(seconds=1)).isoformat(),  # last complete hour
        (now + dt.timedelta(hours=1)).isoformat(),  # still in progress
    ]
    assert sources._latest_complete_hour_index(timestamps) == 2


def test_latest_complete_hour_index_accepts_open_meteo_style_strings():
    """Open-Meteo's own format omits seconds (e.g. '2026-01-01T10:00')."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    past = (now - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
    future = (now + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
    idx = sources._latest_complete_hour_index([past, future])
    assert idx == 0


def test_latest_complete_hour_index_all_future_raises():
    future = (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=5)).isoformat()
    with pytest.raises(RuntimeError):
        sources._latest_complete_hour_index([future])


def test_latest_complete_hour_index_malformed_string_raises():
    """A malformed timestamp string must raise a controlled error (not
    silently produce a wrong index)."""
    with pytest.raises(ValueError):
        sources._latest_complete_hour_index(["not-a-timestamp"])
